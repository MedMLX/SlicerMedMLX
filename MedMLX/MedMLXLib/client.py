"""MedMLX client for 3D Slicer over MCP Streamable HTTP (``medmlx serve --http``).

Standard library only, so it runs in Slicer's bundled Python and under plain pytest.
Nothing here touches Slicer, VTK or Qt; call it from a worker thread.
"""

from __future__ import annotations

import colorsys
import json
import os
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Iterable

DEFAULT_ENDPOINT = "http://127.0.0.1:8766"
_MCP_PROTOCOL_VERSION = "2025-11-25"
# The server is stateless HTTP (no session, no initialize needed) and caps get_job waits.
_POLL_SECONDS = 2.0
# Tiers in the order the model list shows them; "benchmark" is hidden unless asked for.
TIERS = ("primary", "specialist", "benchmark")

Status = Callable[[str, "float | None"], None]
"""Status line and run fraction in ``[0, 1]`` (``None`` when the server sends no total)."""


class MedMLXError(RuntimeError):
    """A MedMLX call failed; the message is meant for the user."""


class MedMLXConnectionError(MedMLXError):
    """The MedMLX HTTP server could not be reached."""


class MedMLXCancelledError(MedMLXError):
    """The run was cancelled."""


@dataclass(frozen=True)
class LabelInfo:
    """Label value, display name and RGB color in ``[0, 1]``."""

    value: int
    name: str
    color: tuple[float, float, float]


@dataclass(frozen=True)
class ModelInfo:
    """One installed model as listed by ``list_models``."""

    id: str
    label: str
    task: str
    summary: str
    tier: str


@dataclass(frozen=True)
class ImageSlot:
    """One image argument: ``key`` may be dotted (``image_paths.t1``) for a mapping argument."""

    key: str
    title: str
    modality: str


@dataclass(frozen=True)
class InputOption:
    """One way to supply a model's images, with the arguments that select it."""

    title: str
    images: tuple[ImageSlot, ...]
    arguments: dict[str, object] = field(default_factory=lambda: {})


@dataclass(frozen=True)
class TextParameter:
    """A required argument that is not an image, such as a text prompt."""

    name: str
    title: str
    description: str


@dataclass(frozen=True)
class ModelDetails:
    """What the panel needs from ``describe_model``."""

    id: str
    label: str
    summary: str
    options: tuple[InputOption, ...]
    parameters: tuple[TextParameter, ...]
    peak_memory_gb: float | None
    label_count: int
    requires_weights: bool


@dataclass(frozen=True)
class JobResult:
    """A finished run: output paths by role and artifact metadata by role."""

    outputs: dict[str, str]
    artifacts: dict[str, dict[str, object]]
    log_tail: str = ""


def _obj(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        return {}
    return {str(k): v for k, v in cast("dict[object, object]", value).items()}


def _list(value: object) -> list[object]:
    return cast("list[object]", value) if isinstance(value, list) else []


def _number(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def normalize_mcp_url(endpoint: str) -> str:
    """Turn ``host:port`` or a base URL into the ``/mcp`` endpoint URL."""
    raw = endpoint.strip()
    if not raw:
        raise ValueError("MedMLX endpoint URL cannot be empty")
    if "://" not in raw:
        raw = f"http://{raw}"
    parts = urllib.parse.urlsplit(raw)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError(f"Unsupported MedMLX endpoint URL: {endpoint!r}")
    path = parts.path.rstrip("/") or "/mcp"
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def parse_extra_arguments(text: str) -> dict[str, object]:
    """Parse an optional JSON object of extra runner arguments."""
    if not text.strip():
        return {}
    try:
        loaded: object = json.loads(text)
    except ValueError as error:
        raise ValueError(f"Options are not valid JSON: {error}") from error
    if not isinstance(loaded, dict):
        raise ValueError('Options must be a JSON object, such as {"mode": "fast"}')
    return _obj(cast("object", loaded))


def parse_text_value(text: str) -> object:
    """A typed value for a text field: JSON when it parses (lists, numbers), else the text."""
    stripped = text.strip()
    if stripped[:1] in ("[", "{", '"') or stripped in ("true", "false"):
        try:
            return cast("object", json.loads(stripped))
        except ValueError:
            pass
    return stripped


def color_for_label(value: int) -> tuple[float, float, float]:
    """Deterministic, well-separated RGB color for a label value."""
    hue = (value * 0.6180339887498949) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.75 if value % 2 else 0.9, 0.95 if value % 3 else 0.8)
    return (round(r, 4), round(g, 4), round(b, 4))


def _slot_title(key: str, meta: dict[str, object], alone: bool) -> str:
    sequence, modality = meta.get("sequence"), meta.get("modality")
    if isinstance(sequence, str) and sequence:
        return sequence.upper() if len(sequence) <= 5 else sequence.title()
    if alone and isinstance(modality, str) and modality:
        return modality
    name = key.rsplit(".", 1)[-1].removesuffix("_path")
    return name.upper() if len(name) <= 4 else name.replace("_", " ").capitalize()


def parse_model_details(payload: Mapping[str, object]) -> ModelDetails:
    """Build :class:`ModelDetails` from a ``describe_model`` payload.

    Image arguments come from ``input_requirements``; each requirement is one way to
    supply them (SynthSeg takes an MRI, or a CT with ``ct=True``). A model without
    declared requirements gets one slot per required ``*_path`` argument.
    """
    parameters = [_obj(p) for p in _list(payload.get("parameters"))]
    options: list[InputOption] = []
    for requirement in _list(payload.get("input_requirements")):
        item = _obj(requirement)
        images = _obj(item.get("images"))
        slots = tuple(
            ImageSlot(
                key,
                _slot_title(key, _obj(meta), len(images) == 1),
                str(_obj(meta).get("modality") or ""),
            )
            for key, meta in images.items()
        )
        if not slots:
            continue
        modalities = sorted({slot.modality for slot in slots if slot.modality})
        options.append(
            InputOption(" + ".join(modalities) or "Image", slots, _obj(item.get("arguments")))
        )
    if not options:
        keys = [
            str(p["name"])
            for p in parameters
            if p.get("required") is True
            and str(p.get("name", "")).endswith("_path")
            and p.get("name") != "output_dir"
        ]
        if keys:
            slots = tuple(ImageSlot(k, _slot_title(k, {}, len(keys) == 1), "") for k in keys)
            options.append(InputOption("Image", slots))
    image_roots = {slot.key.split(".", 1)[0] for option in options for slot in option.images}
    text_parameters = tuple(
        TextParameter(
            str(p["name"]),
            str(p["name"]).replace("_", " ").capitalize(),
            str(p.get("description") or ""),
        )
        for p in parameters
        if p.get("required") is True
        and p.get("name") not in image_roots
        and p.get("name") != "output_dir"
    )
    labels = payload.get("labels")  # {"1": "spleen", ...} or a list of names
    named = _obj(labels)
    label_count = sum(1 for key in named if key != "0") if named else len(_list(labels))
    return ModelDetails(
        id=str(payload.get("id") or ""),
        label=str(payload.get("label") or payload.get("id") or ""),
        summary=str(payload.get("summary") or ""),
        options=tuple(options),
        parameters=text_parameters,
        peak_memory_gb=_number(payload.get("effective_peak_memory_gb"))
        or _number(payload.get("peak_memory_gb")),
        label_count=label_count,
        requires_weights=payload.get("requires_weights") is True,
    )


def build_run_arguments(
    option: InputOption,
    images: Mapping[str, str],
    output_dir: str,
    parameters: Mapping[str, object] | None = None,
    extra: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Runner arguments: options, the input option's selectors, prompts, images and output.

    Dotted image keys become nested mappings: ``image_paths.t1`` sets
    ``arguments["image_paths"]["t1"]``.
    """
    arguments: dict[str, object] = {**(extra or {}), **option.arguments, **(parameters or {})}
    for slot in option.images:
        if slot.key not in images:
            raise MedMLXError(f"Select a volume for {slot.title}")
        head, _, tail = slot.key.partition(".")
        if tail:
            nested = _obj(arguments.get(head))
            nested[tail] = images[slot.key]
            arguments[head] = nested
        else:
            arguments[head] = images[slot.key]
    arguments["output_dir"] = output_dir
    return arguments


def select_mask(result: JobResult) -> tuple[str, str]:
    """Return ``(role, path)`` of the NIfTI label map in a result, preferring ``mask``."""
    roles = [
        role
        for role, meta in result.artifacts.items()
        if meta.get("kind") in ("label_map", "binary_mask") and role in result.outputs
    ]
    roles.sort(key=lambda role: role != "mask")
    if not roles:
        raise MedMLXError("The run produced no label map or binary mask output")
    return roles[0], result.outputs[roles[0]]


def label_infos(result: JobResult, role: str) -> dict[int, LabelInfo]:
    """Names from the artifact's ``labels`` list (nonzero values) with deterministic colors."""
    infos: dict[int, LabelInfo] = {}
    for entry in _list(result.artifacts[role].get("labels")):
        item = _obj(entry)
        value, name = item.get("value"), item.get("name")
        if (
            isinstance(value, int)
            and not isinstance(value, bool)
            and value > 0
            and (isinstance(name, str) and name.strip())
        ):
            infos[value] = LabelInfo(value, name.strip(), color_for_label(value))
    return infos


def parse_job(payload: dict[str, object]) -> JobResult:
    """Convert a terminal ``JobPayload`` into a ``JobResult`` or raise its failure."""
    state = payload.get("state")
    if state == "cancelled":
        raise MedMLXCancelledError("The MedMLX run was cancelled")
    if state == "failed":
        error = _obj(payload.get("error"))
        message = str(error.get("message") or "The MedMLX run failed")
        hint = error.get("hint")
        raise MedMLXError(f"{message}\n{hint}" if isinstance(hint, str) else message)
    if state != "completed":
        raise MedMLXError(f"Unexpected MedMLX job state: {state!r}")
    result = _obj(payload.get("result"))
    outputs = {
        role: path
        for role, path in _obj(result.get("outputs")).items()
        if isinstance(path, str) and path
    }
    artifacts = {role: _obj(meta) for role, meta in _obj(result.get("artifacts")).items()}
    return JobResult(outputs, artifacts, str(payload.get("log_tail") or ""))


def http_token_path() -> Path:
    """Where ``medmlx serve --http`` keeps its bearer token (under ``$XDG_CONFIG_HOME``)."""
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "medmlx" / "mcp-http-token"


def _authorization() -> dict[str, str]:
    """The bearer header for servers that require one; medmlx 0.14 and older need none.

    Read on every request: the server writes the token the first time it starts.
    """
    try:
        token = http_token_path().read_text(encoding="utf-8").strip()
    except OSError:
        return {}
    return {"Authorization": f"Bearer {token}"} if token else {}


def _tool_payload(result: dict[str, object]) -> dict[str, object]:
    """Decode a ``tools/call`` result: ``structuredContent`` or the JSON text content."""
    texts = [
        str(_obj(entry).get("text"))
        for entry in _list(result.get("content"))
        if _obj(entry).get("type") == "text"
    ]
    if result.get("isError") is True:
        raise MedMLXError(_tool_error_text("\n".join(texts)) or "MedMLX tool call failed")
    structured = _obj(result.get("structuredContent"))
    if structured:
        return structured
    if not texts:
        raise MedMLXError("MedMLX tool response had no content")
    decoded: object = json.loads(texts[0])
    if not isinstance(decoded, dict):
        raise MedMLXError("MedMLX tool response was not a JSON object")
    return _obj(cast("object", decoded))


def _tool_error_text(text: str) -> str:
    """Drop the SDK's ``Error executing tool NAME:`` prefix so the user sees medmlx's words."""
    head, sep, rest = text.partition(": ")
    return rest if sep and head.startswith("Error executing tool") else text


class McpHttpClient:
    """JSON-RPC over MCP Streamable HTTP against ``medmlx serve --http``."""

    def __init__(self, endpoint: str = DEFAULT_ENDPOINT) -> None:
        self.url = normalize_mcp_url(endpoint)
        self._next_id = 1
        self._lock = threading.Lock()
        # No proxies: the server is on loopback and an environment proxy would break it.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _request(
        self,
        method: str,
        params: dict[str, object],
        timeout: float,
        on_progress: Status | None = None,
    ) -> dict[str, object]:
        with self._lock:
            request_id = self._next_id
            self._next_id += 1
        if on_progress is not None:
            # The server only sends notifications/progress for requests that carry a token.
            params = {**params, "_meta": {"progressToken": request_id}}
        payload = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Accept": "application/json, text/event-stream",
                "Content-Type": "application/json",
                "MCP-Protocol-Version": _MCP_PROTOCOL_VERSION,
                **_authorization(),
            },
            method="POST",
        )
        try:
            with self._opener.open(request, timeout=timeout) as response:
                kind = (response.headers.get("Content-Type") or "").split(";")[0].strip()
                if kind == "text/event-stream":
                    message = self._read_sse(response, request_id, on_progress)
                else:
                    message = _obj(json.loads(response.read().decode("utf-8")))
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            raise MedMLXError(f"MedMLX server returned HTTP {error.code}: {body}") from error
        except OSError as error:  # URLError, refused, reset and timeouts
            raise MedMLXConnectionError(
                f"Cannot reach the MedMLX server at {self.url}: {error}"
            ) from error
        if "error" in message:
            raise MedMLXError(str(_obj(message["error"]).get("message") or f"{method} failed"))
        return _obj(message.get("result"))

    @staticmethod
    def _read_sse(
        stream: object,
        request_id: object,
        on_progress: Status | None,
    ) -> dict[str, object]:
        data: list[str] = []
        for raw in cast("Iterable[bytes]", stream):
            line = raw.decode("utf-8").rstrip("\r\n")
            if line.startswith("data:"):
                data.append(line[5:].lstrip(" "))
            elif line == "" and data:
                message = _obj(json.loads("\n".join(data)))
                data.clear()
                if message.get("id") == request_id:
                    return message
                if message.get("method") == "notifications/progress" and on_progress:
                    params = _obj(message.get("params"))
                    text = params.get("message")
                    done, total = _number(params.get("progress")), _number(params.get("total"))
                    fraction = (
                        min(max(done / total, 0.0), 1.0) if done is not None and total else None
                    )
                    if isinstance(text, str) and text:
                        on_progress(text, fraction)
        raise MedMLXError("MedMLX closed the response stream before replying")

    def ping(self, timeout: float = 2.0) -> bool:
        """Whether a MedMLX server answers at this endpoint."""
        try:
            tools = self._request("tools/list", {}, timeout)
        except MedMLXError:
            return False
        names = {_obj(tool).get("name") for tool in _list(tools.get("tools"))}
        return {"run_model", "get_job", "describe_model"} <= names

    def call_tool(
        self,
        name: str,
        arguments: Mapping[str, object],
        *,
        timeout: float = 30.0,
        on_progress: Status | None = None,
    ) -> dict[str, object]:
        """Call one MCP tool and return its decoded JSON payload."""
        params: dict[str, object] = {"name": name, "arguments": dict(arguments)}
        return _tool_payload(self._request("tools/call", params, timeout, on_progress))

    def list_models(self, task: str = "segmentation") -> list[ModelInfo]:
        """Installed models for ``task``, across server pages."""
        models: list[ModelInfo] = []
        while True:
            page = self.call_tool(
                "list_models",
                {"task": task, "limit": 200, "offset": len(models), "verbose": True},
                timeout=60.0,
            )
            rows = [_obj(row) for row in _list(page.get("models"))]
            models += [
                ModelInfo(
                    str(r["id"]),
                    str(r.get("label") or r["id"]),
                    str(r.get("task") or ""),
                    str(r.get("summary") or ""),
                    str(r.get("tier") or "specialist"),
                )
                for r in rows
                if r.get("id")
            ]
            if not rows or not page.get("has_more"):
                return models

    def describe(self, model_id: str) -> ModelDetails:
        """The model's inputs, prompts, memory and label count."""
        return parse_model_details(self.call_tool("describe_model", {"model_id": model_id}))

    def start(self, model_id: str, arguments: Mapping[str, object]) -> dict[str, object]:
        """Start a job and return its initial ``JobPayload``."""
        return self.call_tool("run_model", {"model_id": model_id, "arguments": dict(arguments)})

    def wait(
        self,
        job: dict[str, object],
        cancel: threading.Event,
        on_status: Status,
    ) -> JobResult:
        """Poll a started job to the end; cancel the job if ``cancel`` is set."""
        job_id = str(job["job_id"])
        while job.get("state") == "running":
            if cancel.is_set():
                self.call_tool("cancel_job", {"job_id": job_id})
                raise MedMLXCancelledError("The MedMLX run was cancelled")
            job = self.call_tool(
                "get_job",
                {"job_id": job_id, "wait_seconds": _POLL_SECONDS},
                timeout=_POLL_SECONDS + 15.0,
                on_progress=on_status,
            )
        return parse_job(job)


def run_model(
    endpoint: str,
    model_id: str,
    arguments: Mapping[str, object],
    cancel: threading.Event,
    on_status: Status,
) -> JobResult:
    """Start ``model_id`` on the server and wait for its result."""
    client = McpHttpClient(endpoint)
    on_status("Starting", None)
    job = client.start(model_id, arguments)
    on_status("Running", None)
    return client.wait(job, cancel, on_status)
