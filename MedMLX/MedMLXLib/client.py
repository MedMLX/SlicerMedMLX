"""MedMLX client for 3D Slicer over MCP Streamable HTTP (``medmlx serve --http``).

Standard library only, so it runs in Slicer's bundled Python and under plain pytest.
Nothing here touches Slicer, VTK or Qt; call it from a worker thread.
"""

from __future__ import annotations

import http.client
import json
import math
import os
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, TYPE_CHECKING, cast

from MedMLXLib.colors import (
    TerminologyInfo,
    anatomical_color,
    fallback_color,
    terminology_for_label,
)
from MedMLXLib.models import guide_for

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

DEFAULT_ENDPOINT = "http://127.0.0.1:8766"
_MCP_PROTOCOL_VERSION = "2025-11-25"
# The server is stateless HTTP (no session, no initialize needed) and caps get_job waits.
_POLL_SECONDS = 2.0
# A busy Mac can drop or delay one poll while the job keeps running.
_POLL_RETRIES = 3
_RETRY_SECONDS = 0.5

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
    terminology: TerminologyInfo | None = None


@dataclass(frozen=True)
class ModelInfo:
    """One installed model as listed by ``list_models``."""

    id: str
    label: str
    task: str
    summary: str
    superseded_by: str | None = None
    species: str = "human"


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
    mask_alternative: str | None = None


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
    single_label: str | None = None
    supports_mirroring: bool = False
    task: str = "segmentation"
    cohort_supported: bool = False
    setup_supported: bool = False
    optional_image_slots: tuple[ImageSlot, ...] = ()

    @property
    def supports_2d(self) -> bool:
        return guide_for(self.id).supports_2d

    def run_options(self, text: str, *, mirroring: bool = False) -> dict[str, object]:
        """Set mirroring explicitly so the worker cannot default to test-time flips."""
        options = parse_extra_arguments(text)
        if self.supports_mirroring:
            if not isinstance(options.setdefault("use_mirroring", mirroring), bool):
                raise ValueError("use_mirroring must be true or false.")
        elif "use_mirroring" in options:
            raise ValueError("This model does not support use_mirroring. Remove it from Options.")
        return options

    @property
    def uses_pixels(self) -> bool:
        """These runners take a single image in pixel coordinates."""
        return guide_for(self.id).requires_2d


@dataclass(frozen=True)
class JobResult:
    """A finished run: output paths by role and artifact metadata by role."""

    outputs: dict[str, str]
    artifacts: dict[str, dict[str, object]]
    log_tail: str = ""
    mirroring_used: bool | None = None


@dataclass(frozen=True)
class ModelReadinessInfo:
    model_id: str
    runtime_ready: bool
    weights_source: str
    fits_memory: bool | None
    peak_memory_gb: float | None
    available_gb: float | None
    reason: str | None = None
    setup_hint: str | None = None


@dataclass(frozen=True)
class RuntimeInfo:
    root: str
    version: str | None
    mlx_usable: bool
    device_name: str
    total_memory_gb: float | None
    available_memory_gb: float | None
    restrict_paths: bool = False


@dataclass(frozen=True)
class RunCheckResult:
    run_ready: bool | None
    reason: str | None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class MaskArtifact:
    role: str
    path: str
    name: str
    labels: dict[int, LabelInfo]
    is_npy_instances: bool = False
    is_primary: bool = False
    is_npz_masks: bool = False


@dataclass(frozen=True)
class VolumeArtifact:
    role: str
    path: str
    name: str
    kind: str


@dataclass(frozen=True)
class TransformArtifact:
    role: str
    path: str
    name: str


@dataclass(frozen=True)
class TableArtifact:
    role: str
    path: str
    name: str
    kind: str


@dataclass(frozen=True)
class DetectionBox:
    center_ras: tuple[float, float, float]
    size_mm: tuple[float, float, float]
    score: float
    label: str


@dataclass(frozen=True)
class RunArtifacts:
    masks: tuple[MaskArtifact, ...]
    volumes: tuple[VolumeArtifact, ...]
    transforms: tuple[TransformArtifact, ...]
    tables: tuple[TableArtifact, ...]
    detections_path: str | None = None
    report_text: str | None = None


@dataclass(frozen=True)
class SessionInfo:
    session_id: str
    job_id: str
    model_id: str
    methods: tuple[str, ...]
    load_seconds: float
    idle_timeout_seconds: float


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
    host = parts.hostname
    if host not in ("127.0.0.1", "localhost", "::1") or parts.username is not None:
        raise ValueError(
            "MedMLX endpoint must use a loopback address (127.0.0.1, localhost, or ::1)"
        )
    authority = "[::1]" if host == "::1" else host
    if parts.port is not None:
        authority += f":{parts.port}"
    path = parts.path.rstrip("/") or "/mcp"
    return urllib.parse.urlunsplit((parts.scheme, authority, path, "", ""))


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


def color_for_label(value: int, name: str = "") -> tuple[float, float, float]:
    return anatomical_color(name, value) if name else fallback_color(value)


def matches_acquisition(name: str, title: str) -> bool:
    """Match a sequence token without treating contrast-enhanced T1 as plain T1."""
    tokens = re.findall("[a-z0-9]+", name.lower())
    wanted = title.lower()
    contrast = {"ce", "post", "contrast", "gd", "gad", "gadolinium", "t1ce"}
    if wanted == "t1" and contrast.intersection(tokens):
        return False
    return wanted in tokens


def _slot_title(key: str, meta: dict[str, object], alone: bool) -> str:
    sequence, modality = meta.get("sequence"), meta.get("modality")
    # Multi-image keys identify the acquisition even when two share a sequence.
    name = key.rsplit(".", 1)[-1].removesuffix("_path")
    if isinstance(sequence, str) and sequence and (alone or sequence == name):
        return sequence.upper() if len(sequence) <= 5 else sequence.title()
    if alone and isinstance(modality, str) and modality:
        return modality
    return name.upper() if len(name) <= 4 else name.replace("_", " ").capitalize()


def parse_model_details(payload: Mapping[str, object]) -> ModelDetails:
    """Build :class:`ModelDetails` from a ``describe_model`` payload.

    Image arguments come from ``input_requirements``; each requirement is one way to
    supply them (SynthSeg takes an MRI, or a CT with ``ct=True``). For runners
    with an image or video/folder choice, Slicer supplies the single image.
    """
    parameters = [_obj(p) for p in _list(payload.get("parameters"))]
    model_id = str(payload.get("id") or "")
    options: list[InputOption] = []
    optional_slots: tuple[ImageSlot, ...] = ()
    # Registration modalities are explicit controls. Provider option selectors
    # would otherwise replace the selected modalities in build_run_arguments.
    if model_id in {"unigradicon", "multigradicon"}:
        options.append(
            InputOption(
                "Registration",
                (
                    ImageSlot("moving_path", "Moving", ""),
                    ImageSlot("fixed_path", "Fixed", ""),
                ),
            )
        )
        optional_slots = (ImageSlot("moving_segmentation_path", "Moving mask", ""),)
    elif model_id == "measure":
        options.append(
            InputOption(
                "Scan", (ImageSlot("image_path", "Scan", ""),), mask_alternative="mask_path"
            )
        )
        optional_slots = (ImageSlot("mask_path", "Existing mask", ""),)
    elif model_id == "compare-scans":
        options.append(
            InputOption(
                "Scans",
                (
                    ImageSlot("baseline_path", "Baseline", ""),
                    ImageSlot("followup_path", "Follow-up", ""),
                ),
            )
        )
    elif model_id == "nninteractive":
        optional_slots = (ImageSlot("initial_mask_path", "Initial mask", ""),)
    elif model_id == "medsam2":
        optional_slots = (ImageSlot("prompt_mask_path", "Prompt mask", ""),)
    requirements = [] if options else _list(payload.get("input_requirements"))
    for requirement in requirements:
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
        title = " + ".join(modalities) or "Image"
        arguments = _obj(item.get("arguments"))
        if len(slots) == 1:
            meta = _obj(images[slots[0].key])
            selector = arguments.get("modality")
            if isinstance(selector, str) and selector.startswith(title + "_"):
                title += " " + selector[len(title) + 1 :].lower().replace("_", " ")
            elif meta.get("sequence"):
                title += " " + slots[0].title
            elif meta.get("phase"):
                title += " " + str(meta["phase"]).replace("_", " ")
        options.append(InputOption(title, slots, arguments))
    if not options:
        keys = [
            str(p["name"])
            for p in parameters
            if p.get("required") is True
            and str(p.get("name", "")).endswith("_path")
            and p.get("name") not in ("weights_path", "video_path")
        ]
        if not keys and any(p.get("name") == "image_path" for p in parameters):
            keys = ["image_path"]
        if keys:
            slots = tuple(ImageSlot(k, _slot_title(k, {}, len(keys) == 1), "") for k in keys)
            # SAM3's primary result is an instance stack. Request a source-sized PNG.
            selectors: dict[str, object] = {}
            if payload.get("id") == "sam3":
                selectors["save_union_mask"] = True
            options.append(InputOption("Image", slots, selectors))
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
    if named:
        nonzero = [str(name) for key, name in named.items() if key != "0" and name]
        label_count = sum(1 for key in named if key != "0")
    else:
        entries = _list(labels)
        nonzero = [str(entry) for entry in entries if entry]
        label_count = len(entries)
    single_label = (
        nonzero[0].replace("_", " ").strip() or None
        if label_count == 1 and len(nonzero) == 1
        else None
    )
    return ModelDetails(
        id=model_id,
        task=str(payload.get("task") or "segmentation"),
        cohort_supported=bool(payload.get("cohort_supported", payload.get("cohort"))),
        # In 0.18 requires_weights includes manual installations. Only readiness
        # (weights.source) can establish downloadability if this flag is absent.
        setup_supported=payload.get("setup_supported") is True,
        optional_image_slots=optional_slots,
        label=str(payload.get("label") or payload.get("id") or ""),
        summary=str(payload.get("summary") or ""),
        options=tuple(options),
        parameters=text_parameters,
        peak_memory_gb=_number(payload.get("effective_peak_memory_gb"))
        or _number(payload.get("peak_memory_gb")),
        label_count=label_count,
        single_label=single_label,
        supports_mirroring=any(
            p.get("name") == "use_mirroring"
            and not p.get("required")
            and (p.get("annotation") == "bool" or isinstance(p.get("default"), bool))
            for p in parameters
        ),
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
    mask_key = option.mask_alternative
    if mask_key and mask_key in images:
        arguments[mask_key] = images[mask_key]
    measuring_mask = bool(mask_key and arguments.get(mask_key))
    if measuring_mask:
        # Existing masks bypass segmentation. MedMLX rejects a resolution tier here.
        arguments.pop("mode", None)
    for slot in option.images:
        if slot.key not in images:
            if measuring_mask:
                continue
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


# BioMedParse also publishes instance IDs. Prefer the prompt labels.
_MASK_PRIORITY = {"mask": 0, "mask_nifti": 1, "union_mask": 2}


def select_mask(result: JobResult) -> tuple[str, str]:
    """Prefer the primary mask among the label images Slicer can load."""
    roles = [
        role
        for role, meta in result.artifacts.items()
        if meta.get("kind") in ("label_map", "binary_mask")
        and role in result.outputs
        and not result.outputs[role].lower().endswith((".npy", ".npz"))
    ]
    roles.sort(key=lambda role: _MASK_PRIORITY.get(role, 3))
    if not roles:
        raise MedMLXError("The run produced no label map or binary mask that Slicer can load.")
    return roles[0], result.outputs[roles[0]]


def label_infos(result: JobResult, role: str) -> dict[int, LabelInfo]:
    """Names from the artifact's ``labels`` list (nonzero values) with deterministic colors."""
    infos: dict[int, LabelInfo] = {}
    for entry in _list(result.artifacts.get(role, {}).get("labels")):
        item = _obj(entry)
        value, name = item.get("value"), item.get("name")
        if (
            isinstance(value, int)
            and not isinstance(value, bool)
            and value > 0
            and (isinstance(name, str) and name.strip())
        ):
            name = name.strip()
            infos[value] = LabelInfo(
                value, name, anatomical_color(name, value), terminology_for_label(name)
            )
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
        text = f"{message}\n{hint}" if isinstance(hint, str) else message
        # A crashed worker explains itself only in its log.
        log_tail = str(payload.get("log_tail") or "").strip()
        if log_tail and log_tail not in text:
            text = f"{text}\n{log_tail}"
        raise MedMLXError(text)
    if state != "completed":
        raise MedMLXError(f"Unexpected MedMLX job state: {state!r}")
    return _parse_result(payload)


def _parse_result(payload: Mapping[str, object]) -> JobResult:
    if payload.get("outputs_error"):
        raise MedMLXError(str(payload["outputs_error"]))
    result = _obj(payload.get("result"))
    outputs = {
        role: path
        for role, path in _obj(result.get("outputs")).items()
        if isinstance(path, str) and path
    }
    artifacts = {role: _obj(meta) for role, meta in _obj(result.get("artifacts")).items()}
    axes = _obj(result.get("details")).get("mirroring_axes")
    return JobResult(
        outputs,
        artifacts,
        str(payload.get("log_tail") or ""),
        mirroring_used=bool(cast("list[object]", axes)) if isinstance(axes, list) else None,
    )


def http_token_path() -> Path:
    """Where ``medmlx serve --http`` keeps its bearer token (under ``$XDG_CONFIG_HOME``)."""
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "medmlx" / "mcp-http-token"


def _authorization() -> dict[str, str]:
    """The server's bearer header, or nothing when it has written no token.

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
    try:
        decoded: object = json.loads(texts[0])
    except ValueError as error:
        raise MedMLXError("MedMLX tool response was not valid JSON") from error
    if not isinstance(decoded, dict):
        raise MedMLXError("MedMLX tool response was not a JSON object")
    return _obj(cast("object", decoded))


def _tool_error_text(text: str) -> str:
    """Drop the SDK's ``Error executing tool NAME:`` prefix so the user sees medmlx's words."""
    head, sep, rest = text.partition(": ")
    return rest if sep and head.startswith("Error executing tool") else text


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse redirects: urllib would forward the bearer token to the new address."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
        newurl: str,
    ) -> None:
        raise urllib.error.HTTPError(req.full_url, code, msg, headers, fp)


class _HttpStatusError(MedMLXError):
    """Non-2xx HTTP response from the endpoint."""

    def __init__(self, code: int, message: str, www_authenticate: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.www_authenticate = www_authenticate


class McpHttpClient:
    """JSON-RPC over MCP Streamable HTTP against ``medmlx serve --http``."""

    def __init__(self, endpoint: str = DEFAULT_ENDPOINT) -> None:
        self.url = normalize_mcp_url(endpoint)
        self._next_id = 1
        self._lock = threading.Lock()
        # No proxies: the server is on loopback and an environment proxy would break it.
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), _NoRedirectHandler()
        )

    def _request(
        self,
        method: str,
        params: dict[str, object],
        timeout: float,
        on_progress: Status | None = None,
        *,
        authenticate: bool = True,
    ) -> dict[str, object]:
        with self._lock:
            request_id = self._next_id
            self._next_id += 1
        if on_progress is not None:
            # The server only sends notifications/progress for requests that carry a token.
            params = {**params, "_meta": {"progressToken": request_id}}
        payload = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            "MCP-Protocol-Version": _MCP_PROTOCOL_VERSION,
        }
        if authenticate:
            headers.update(_authorization())
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            message = self._send(request, request_id, timeout, on_progress)
        except (OSError, http.client.IncompleteRead) as error:  # refused, reset, late or cut off
            raise MedMLXConnectionError(
                f"Cannot reach the MedMLX server. Restart it, then try again.\n{self.url}: {error}"
            ) from error
        except (http.client.HTTPException, ValueError) as error:  # another program's port
            raise MedMLXError(
                f"The reply from {self.url} is not from MedMLX ({type(error).__name__})"
            ) from error
        if "error" in message:
            raise MedMLXError(str(_obj(message["error"]).get("message") or f"{method} failed"))
        return _obj(message.get("result"))

    def _send(
        self,
        request: urllib.request.Request,
        request_id: int,
        timeout: float,
        on_progress: Status | None,
    ) -> dict[str, object]:
        try:
            with self._opener.open(request, timeout=timeout) as response:
                kind = (response.headers.get("Content-Type") or "").split(";")[0].strip()
                if kind == "text/event-stream":
                    return self._read_sse(response, request_id, on_progress)
                return _obj(json.loads(response.read().decode("utf-8")))
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            challenge = str(error.headers.get("WWW-Authenticate") or "") if error.headers else ""
            raise _HttpStatusError(
                error.code, f"MedMLX server returned HTTP {error.code}: {body}", challenge
            ) from error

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
        raise MedMLXConnectionError("MedMLX closed the response stream before replying")

    @staticmethod
    def _has_medmlx_tools(tools: dict[str, object]) -> bool:
        names = {
            name
            for tool in _list(tools.get("tools"))
            if isinstance(name := _obj(tool).get("name"), str)
        }
        return {"run_model", "get_job", "describe_model"} <= names

    def ping(self, timeout: float = 2.0) -> bool:
        """Whether a MedMLX server answers at this endpoint.

        Probe without credentials, then retry with the token only after an MCP
        Bearer 401 challenge. This avoids sending credentials to unrelated listeners.
        A local process can imitate the challenge, so it does not prove server identity.
        """
        try:
            tools = self._request("tools/list", {}, timeout, authenticate=False)
            return self._has_medmlx_tools(tools)
        except _HttpStatusError as error:
            challenge = error.www_authenticate
            if error.code != 401 or not (
                challenge.lower().startswith("bearer")
                and "/.well-known/oauth-protected-resource" in challenge
            ):
                return False
        except MedMLXError:
            return False
        try:
            tools = self._request("tools/list", {}, timeout, authenticate=True)
        except MedMLXError:
            return False
        return self._has_medmlx_tools(tools)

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

    def list_models(self, task: str | None = "segmentation") -> list[ModelInfo]:
        """Installed models for ``task``, across server pages."""
        models: list[ModelInfo] = []
        arguments: dict[str, object] = {"limit": 200, "verbose": True}
        if task is not None:
            arguments["task"] = task
        offset = 0
        while True:
            page = self.call_tool("list_models", {**arguments, "offset": offset}, timeout=60.0)
            rows = [_obj(row) for row in _list(page.get("models"))]
            models += [
                ModelInfo(
                    str(r["id"]),
                    str(r.get("label") or r["id"]),
                    str(r.get("task") or ""),
                    str(r.get("summary") or ""),
                    str(r.get("superseded_by") or "").strip() or None,
                    str(r.get("species") or "").strip().lower() or "human",
                )
                for r in rows
                if r.get("id")
            ]
            if not rows or not page.get("has_more"):
                return models
            offset += len(rows)

    def has_model(self, model_id: str, *, task: str | None = None) -> bool:
        return any(model.id == model_id for model in self.list_models(task))

    def runtime_info(self, timeout: float = 15.0) -> RuntimeInfo:
        payload = self.call_tool("runtime_info", {}, timeout=timeout)
        mlx = _obj(payload.get("mlx"))
        memory = _obj(payload.get("memory"))
        version = payload.get("version") or _obj(payload.get("packages")).get("medmlx")
        restricted = payload.get("restrict_paths") is True
        if version is None and "restrict_paths" not in payload:
            # 0.18 reports only mlx, medmlx-core and mcp package versions. The
            # server's own version and path policy are in the MCP handshake.
            hello = self._request(
                "initialize",
                {
                    "protocolVersion": _MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "SlicerMedMLX", "version": "0.1.0"},
                },
                timeout,
            )
            version = _obj(hello.get("serverInfo")).get("version")
            restricted = "Path arguments outside this root are rejected" in str(
                hello.get("instructions") or ""
            )
        return RuntimeInfo(
            str(payload.get("root") or ""),
            str(version) if version else None,
            mlx.get("usable") is True,
            str(_obj(mlx.get("device_info")).get("device_name") or ""),
            _number(memory.get("total_gb")),
            _number(memory.get("available_gb")),
            restricted,
        )

    def model_readiness(
        self,
        model_ids: Sequence[str] | None = None,
        *,
        full: bool = True,
        timeout: float = 60.0,
    ) -> dict[str, ModelReadinessInfo]:
        arguments: dict[str, object] = {"limit": 200, "full": full}
        if model_ids is not None:
            arguments["model_ids"] = list(model_ids)
        models: dict[str, ModelReadinessInfo] = {}
        offset = 0
        while True:
            page = self.call_tool(
                "model_readiness", {**arguments, "offset": offset}, timeout=timeout
            )
            rows = _list(page.get("models"))
            for item in rows:
                row = _obj(item)
                model_id = str(row["id"])
                memory = _obj(row.get("memory"))
                fits = memory.get("fits")
                peak = _number(memory.get("effective_peak_memory_gb"))
                models[model_id] = ModelReadinessInfo(
                    model_id,
                    row.get("runtime_ready") is True,
                    str(_obj(row.get("weights")).get("source") or ""),
                    fits if isinstance(fits, bool) else None,
                    peak if peak is not None else _number(memory.get("peak_memory_gb")),
                    _number(memory.get("available_gb")),
                    str(row.get("reason") or "") or None,
                    str(row.get("setup_hint") or "") or None,
                )
            if not rows or not page.get("has_more"):
                return models
            offset += len(rows)

    def setup_model(self, model_id: str, cancel: threading.Event, on_status: Status) -> JobResult:
        if cancel.is_set():
            raise MedMLXCancelledError("The MedMLX setup was cancelled")
        job = self.call_tool("setup_model", {"model_id": model_id}, timeout=120.0)
        return self.wait(job, cancel, on_status)

    def check_run(
        self,
        model_id: str,
        arguments: Mapping[str, object],
        timeout: float = 30.0,
    ) -> RunCheckResult:
        payload = self.call_tool(
            "check_run",
            {"model_id": model_id, "arguments": dict(arguments)},
            timeout=timeout,
        )
        ready = payload.get("run_ready")
        return RunCheckResult(
            ready if isinstance(ready, bool) else None,
            str(payload.get("reason") or "") or None,
            tuple(str(warning) for warning in _list(payload.get("warnings"))),
        )

    def open_session(
        self,
        model_id: str,
        preparation: Mapping[str, object] | None = None,
        *,
        idle_timeout_seconds: float = 300.0,
        timeout: float = 300.0,
    ) -> SessionInfo:
        arguments: dict[str, object] = {
            "model_id": model_id,
            "idle_timeout_seconds": idle_timeout_seconds,
        }
        if preparation is not None:
            arguments["preparation"] = dict(preparation)
        row = self.call_tool("open_session", arguments, timeout=timeout)
        return SessionInfo(
            str(row["session_id"]),
            str(row["job_id"]),
            str(row["model_id"]),
            tuple(str(method) for method in _list(row.get("methods"))),
            _number(row.get("load_seconds")) or 0.0,
            _number(row.get("idle_timeout_seconds")) or idle_timeout_seconds,
        )

    def session_step(
        self,
        session_id: str,
        method: str = "run",
        arguments: Mapping[str, object] | None = None,
        *,
        timeout: float = 300.0,
    ) -> JobResult:
        row = self.call_tool(
            "session_step",
            {
                "session_id": session_id,
                "method": method,
                "arguments": dict(arguments or {}),
            },
            timeout=timeout,
        )
        if row.get("ok") is not True:
            error = _obj(row.get("error"))
            message = str(error.get("message") or "The MedMLX session step failed")
            if error.get("hint"):
                message += f"\n{error['hint']}"
            raise MedMLXError(message)
        return _parse_result(row)

    def close_session(self, session_id: str, *, timeout: float = 30.0) -> None:
        self.call_tool("close_session", {"session_id": session_id}, timeout=timeout)

    def describe(self, model_id: str) -> ModelDetails:
        """The model's inputs, prompts, memory and label count."""
        return parse_model_details(self.call_tool("describe_model", {"model_id": model_id}))

    def start(self, model_id: str, arguments: Mapping[str, object]) -> dict[str, object]:
        """Start a job and return its initial ``JobPayload``.

        The server checks the inputs before it replies. Giving up early would leave a job
        running that nothing here can cancel.
        """
        return self.call_tool(
            "run_model", {"model_id": model_id, "arguments": dict(arguments)}, timeout=120.0
        )

    def wait(
        self,
        job: dict[str, object],
        cancel: threading.Event,
        on_status: Status,
    ) -> JobResult:
        """Poll a started job to the end; cancel the job if ``cancel`` is set.

        Dropped polls are retried. If polling fails for good, ask the server to stop the
        job so it does not hold the GPU unseen.
        """
        job_id = str(job["job_id"])
        failures = 0
        while job.get("state") == "running":
            if cancel.is_set():
                self.call_tool("cancel_job", {"job_id": job_id})
                raise MedMLXCancelledError("The MedMLX run was cancelled")
            try:
                job = self.call_tool(
                    "get_job",
                    {"job_id": job_id, "wait_seconds": _POLL_SECONDS},
                    timeout=_POLL_SECONDS + 15.0,
                    on_progress=on_status,
                )
                state = job.get("state")
                if state not in ("running", "completed", "failed", "cancelled"):
                    raise MedMLXError(f"Unexpected MedMLX job state: {state!r}")
            except Exception as error:
                failures += 1
                if isinstance(error, MedMLXConnectionError) and failures <= _POLL_RETRIES:
                    cancel.wait(_RETRY_SECONDS)
                    continue
                with suppress(Exception):  # report the polling error, not this one
                    self.call_tool("cancel_job", {"job_id": job_id}, timeout=5.0)
                raise
            failures = 0
        # Cancel can arrive while the final get_job request is in flight.
        if cancel.is_set():
            raise MedMLXCancelledError("The MedMLX run was cancelled")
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
    if cancel.is_set():
        raise MedMLXCancelledError("The MedMLX run was cancelled")
    job = client.start(model_id, arguments)
    on_status("Running", None)
    return client.wait(job, cancel, on_status)


_MASK_ROLES = frozenset(
    {
        "mask",
        "mask_nifti",
        "union_mask",
        "regrouped",
        "lobes",
        "instances_nifti",
        "warped_segmentation",
        "baseline_mask",
        "followup_mask",
    }
)
_VOLUME_ROLES = frozenset({"warped_moving", "aligned_baseline", "probabilities", "posteriors"})


def extract_artifacts(result: JobResult, model_id: str = "") -> RunArtifacts:
    """Group outputs for import. Keep SAM 3 pixel detections separate from RAS boxes."""
    mask_roles: list[str] = []
    volumes: list[VolumeArtifact] = []
    transforms: list[TransformArtifact] = []
    tables: list[TableArtifact] = []
    reports: list[str] = []
    detections = None
    for role, path in result.outputs.items():
        meta = result.artifacts.get(role, {})
        kind = str(meta.get("kind") or "")
        name = role.replace("_", " ").capitalize()
        lower = path.lower()
        nifti = lower.endswith((".nii", ".nii.gz"))
        instances = model_id == "sam3" and Path(path).name.lower() == "masks.npy"
        # Only the 2D BioMedParse result needs the archive. Volume runs also
        # expose the same prompt labels in physical space as mask_nifti.
        prompt_archive = (
            model_id.startswith("biomedparse")
            and role == "mask"
            and lower.endswith(".npz")
            and "mask_nifti" not in result.outputs
        )
        if lower.endswith(".csv"):
            tables.append(TableArtifact(role, path, name, kind or "table"))
        elif lower.endswith(".txt") or (role == "report" and not lower.endswith(".json")):
            report = Path(path)
            with suppress(OSError):
                if report.is_file() and not report.is_symlink():
                    reports.append(report.read_text(encoding="utf-8", errors="replace"))
        elif role == "detections" and lower.endswith(".json"):
            if model_id != "sam3" and meta.get("coordinate_space") != "pixel":
                detections = path
        elif nifti and (kind == "transform" or role == "displacement_field"):
            transforms.append(TransformArtifact(role, path, name))
        elif nifti and (role in _VOLUME_ROLES or role.endswith("_probabilities")):
            volumes.append(VolumeArtifact(role, path, name, kind or role))
        elif (
            instances
            or prompt_archive
            or (
                (nifti or lower.endswith((".png", ".nrrd", ".mha", ".mhd")))
                and (
                    kind in ("label_map", "binary_mask")
                    or role in _MASK_ROLES
                    or (role.startswith("region_") and not kind)
                )
            )
        ):
            mask_roles.append(role)
    # A provider can omit artifact metadata. Apply select_mask's order even
    # when a role alone identified the image. NPY instances follow the union.
    mask_roles.sort(
        key=lambda role: (
            result.outputs[role].lower().endswith(".npy"),
            _MASK_PRIORITY.get(role, 3),
        )
    )
    masks = tuple(
        MaskArtifact(
            role,
            result.outputs[role],
            role.replace("_", " ").capitalize(),
            label_infos(result, role),
            is_npy_instances=result.outputs[role].lower().endswith(".npy"),
            is_primary=i == 0,
            is_npz_masks=result.outputs[role].lower().endswith(".npz"),
        )
        for i, role in enumerate(mask_roles)
    )
    return RunArtifacts(
        masks,
        tuple(volumes),
        tuple(transforms),
        tuple(tables),
        detections,
        "\n\n".join(reports) or None,
    )


def parse_detections_file(path: Path) -> list[DetectionBox]:
    """Read center/size boxes already expressed in NIfTI RAS millimeters."""
    try:
        data = _obj(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError) as error:
        raise MedMLXError(f"Cannot read detections: {error}") from error
    if (
        data.get("schema_version") != "medmlx.detections.v1"
        or data.get("coordinate_space", "image_physical") != "image_physical"
        or data.get("coordinate_convention", "nifti_ras") != "nifti_ras"
        or data.get("box_mode", "cccwhd") != "cccwhd"
        or data.get("units", "mm") != "mm"
        or not isinstance(data.get("detections"), list)
    ):
        raise MedMLXError("Expected medmlx.detections.v1 center/size boxes in RAS mm.")
    classes = _obj(data.get("classes"))
    boxes: list[DetectionBox] = []
    for i, row in enumerate(_list(data["detections"])):
        item = _obj(row)
        fields = _list(item.get("box"))
        values = [n for v in fields if (n := _number(v)) is not None and math.isfinite(n)]
        score = _number(item.get("score"))
        if (
            len(fields) != 6
            or len(values) != 6
            or min(values[3:]) <= 0
            or score is None
            or not math.isfinite(score)
        ):
            raise MedMLXError(f"Invalid box or score at detection {i}.")
        x, y, z, w, h, d = values
        label = str(item.get("label", "nodule"))
        boxes.append(DetectionBox((x, y, z), (w, h, d), score, str(classes.get(label, label))))
    return boxes


def _ijk(coords: Sequence[int]) -> list[int]:
    if len(coords) != 3 or any(type(v) is not int or v < 0 for v in coords):
        raise ValueError("Expected three nonnegative integer voxel indices.")
    return list(coords)


def _slice_box(bounds: Sequence[tuple[int, int]]) -> list[list[int]]:
    if any(lo < 0 or lo >= hi for lo, hi in bounds) or not any(hi - lo == 1 for lo, hi in bounds):
        raise ValueError("A single-slice box must span one voxel along at least one axis.")
    return [list(pair) for pair in bounds]


def _prompt_output(
    positive: bool, output_dir: str, image_path: str | None, overwrite: bool
) -> dict[str, object]:
    args: dict[str, object] = {
        "label": int(positive),
        "output_dir": output_dir,
        "overwrite": overwrite,
    }
    if image_path is not None:
        args["image_path"] = image_path
    return args


def nninteractive_point_args(
    point_ijk: Sequence[int],
    positive: bool,
    output_dir: str,
    *,
    image_path: str | None = None,
    overwrite: bool = True,
) -> dict[str, object]:
    """Build one add_prompt call in stored NIfTI axis order."""
    return {"point": _ijk(point_ijk), **_prompt_output(positive, output_dir, image_path, overwrite)}


def nninteractive_box_args(
    ijk_min: Sequence[int],
    ijk_max: Sequence[int],
    positive: bool,
    output_dir: str,
    *,
    image_path: str | None = None,
    overwrite: bool = True,
) -> dict[str, object]:
    """Convert inclusive IJK corners (one axis equal) to half-open voxel ranges."""
    lower, upper = _ijk(ijk_min), _ijk(ijk_max)
    box = _slice_box([(lower[i], upper[i] + 1) for i in range(3)])
    return {"box": box, **_prompt_output(positive, output_dir, image_path, overwrite)}


def nninteractive_batch_args(
    points_ijk: Sequence[tuple[int, int, int, int]],
    boxes: Sequence[tuple[tuple[int, int], tuple[int, int], tuple[int, int], int]] = (),
    scribble_paths: Sequence[tuple[str, int]] = (),
    lasso_paths: Sequence[tuple[str, int]] = (),
) -> dict[str, object]:
    """Build run/refine arguments. Batch boxes already contain half-open ranges."""
    if not (boxes or scribble_paths or lasso_paths):
        return {
            "points_voxels": [_ijk(point[:3]) for point in points_ijk],
            "point_labels": [point[3] for point in points_ijk],
        }
    prompts: list[dict[str, object]] = [
        {"point": _ijk(point[:3]), "label": point[3]} for point in points_ijk
    ]
    for x, y, z, label in boxes:
        prompts.append({"box": _slice_box((x, y, z)), "label": label})
    for path, label in scribble_paths:
        prompts.append({"scribble_path": path, "label": label})
    for path, label in lasso_paths:
        prompts.append({"lasso_path": path, "label": label})
    return {"prompts": prompts}


def medsam2_prompt_args(
    *,
    points_xy: Sequence[tuple[float, float, int]] = (),
    box_xyxy: tuple[float, float, float, float] | None = None,
    frame_index: int = 0,
) -> dict[str, object]:
    args: dict[str, object] = {"frame_index": frame_index}
    if points_xy:
        args["points_xy_pixels"] = [[x, y] for x, y, _ in points_xy]
        args["point_labels"] = [label for _, _, label in points_xy]
    if box_xyxy is not None:
        args["box_xyxy_pixels"] = list(box_xyxy)
    return args


def vista3d_prompt_args(points_ijk: Sequence[tuple[int, int, int, int]]) -> dict[str, object]:
    return {
        "interactive": True,
        "points": [list(point[:3]) for point in points_ijk],
        "point_labels": [point[3] for point in points_ijk],
    }


def sam3_prompt_args(
    *,
    width: int,
    height: int,
    points_xy: Sequence[tuple[float, float, bool]] = (),
    box_xyxy: tuple[float, float, float, float] | None = None,
    box_label: bool = True,
) -> dict[str, object]:
    """Normalize pixel prompts to image fractions, with boxes in center/size order."""
    if width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive.")
    args: dict[str, object] = {}
    if points_xy:
        if any(not (0 <= x <= width and 0 <= y <= height) for x, y, _ in points_xy):
            raise ValueError("Point outside the image.")
        args["point_xy_normalized"] = [[x / width, y / height] for x, y, _ in points_xy]
        args["point_label"] = [label for _, _, label in points_xy]
    if box_xyxy is not None:
        x0, y0, x1, y1 = box_xyxy
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError("Expected an ordered box inside the image.")
        args["box_cxcywh_normalized"] = [
            (x0 + x1) / (2 * width),
            (y0 + y1) / (2 * height),
            (x1 - x0) / width,
            (y1 - y0) / height,
        ]
        args["box_label"] = box_label
    return args
