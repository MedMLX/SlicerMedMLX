"""MedMLX client for 3D Slicer: MCP Streamable HTTP first, ``medmlx run`` as the fallback.

Standard library only, so it runs in Slicer's bundled Python and under plain pytest.
Nothing here touches Slicer, VTK or Qt; call it from a worker thread.
"""

from __future__ import annotations

import colorsys
import json
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import IO, TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Iterable

DEFAULT_ENDPOINT = "http://127.0.0.1:8766"
_MCP_PROTOCOL_VERSION = "2025-11-25"
# The server is stateless HTTP (no session, no initialize needed) and caps get_job waits.
_POLL_SECONDS = 2.0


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
    task: str
    summary: str


@dataclass(frozen=True)
class JobResult:
    """A finished run: output paths by role and artifact metadata by role."""

    transport: str
    outputs: dict[str, str]
    artifacts: dict[str, dict[str, object]]
    log_tail: str = ""


def _obj(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        return {}
    return {str(k): v for k, v in cast("dict[object, object]", value).items()}


def _list(value: object) -> list[object]:
    return cast("list[object]", value) if isinstance(value, list) else []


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
    loaded: object = json.loads(text)
    if not isinstance(loaded, dict):
        raise ValueError("Extra arguments must be a JSON object")
    return _obj(cast("object", loaded))


def color_for_label(value: int) -> tuple[float, float, float]:
    """Deterministic, well-separated RGB color for a label value."""
    hue = (value * 0.6180339887498949) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.75 if value % 2 else 0.9, 0.95 if value % 3 else 0.8)
    return (round(r, 4), round(g, 4), round(b, 4))


def build_run_arguments(
    image_path: str,
    output_dir: str,
    extra: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Runner arguments: ``extra`` plus the exported image and the output folder."""
    return {**(extra or {}), "image_path": image_path, "output_dir": output_dir}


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


def parse_job(payload: dict[str, object], transport: str) -> JobResult:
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
    return JobResult(transport, outputs, artifacts, str(payload.get("log_tail") or ""))


def _tool_payload(result: dict[str, object]) -> dict[str, object]:
    """Decode a ``tools/call`` result: ``structuredContent`` or the JSON text content."""
    texts = [
        str(_obj(entry).get("text"))
        for entry in _list(result.get("content"))
        if _obj(entry).get("type") == "text"
    ]
    if result.get("isError") is True:
        raise MedMLXError("\n".join(texts) or "MedMLX tool call failed")
    structured = _obj(result.get("structuredContent"))
    if structured:
        return structured
    if not texts:
        raise MedMLXError("MedMLX tool response had no content")
    decoded: object = json.loads(texts[0])
    if not isinstance(decoded, dict):
        raise MedMLXError("MedMLX tool response was not a JSON object")
    return _obj(cast("object", decoded))


class McpHttpClient:
    """JSON-RPC over MCP Streamable HTTP against ``medmlx serve --http``."""

    def __init__(self, endpoint: str = DEFAULT_ENDPOINT) -> None:
        self.url = normalize_mcp_url(endpoint)
        self._next_id = 1
        # No proxies: the server is on loopback and an environment proxy would break it.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _post(
        self,
        payload: dict[str, object],
        timeout: float,
        on_progress: Callable[[str], None] | None,
    ) -> dict[str, object]:
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Accept": "application/json, text/event-stream",
                "Content-Type": "application/json",
                "MCP-Protocol-Version": _MCP_PROTOCOL_VERSION,
            },
            method="POST",
        )
        try:
            with self._opener.open(request, timeout=timeout) as response:
                kind = (response.headers.get("Content-Type") or "").split(";")[0].strip()
                if kind == "text/event-stream":
                    return self._read_sse(response, payload["id"], on_progress)
                return _obj(json.loads(response.read().decode("utf-8")))
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            raise MedMLXError(f"MedMLX server returned HTTP {error.code}: {body}") from error
        except OSError as error:  # URLError, refused, reset and timeouts
            raise MedMLXConnectionError(
                f"Cannot reach the MedMLX server at {self.url}: {error}"
            ) from error

    @staticmethod
    def _read_sse(
        stream: object,
        request_id: object,
        on_progress: Callable[[str], None] | None,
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
                    text = _obj(message.get("params")).get("message")
                    if isinstance(text, str) and text:
                        on_progress(text)
        raise MedMLXError("MedMLX closed the response stream before replying")

    def call_tool(
        self,
        name: str,
        arguments: Mapping[str, object],
        *,
        timeout: float = 30.0,
        on_progress: Callable[[str], None] | None = None,
    ) -> dict[str, object]:
        """Call one MCP tool and return its decoded JSON payload."""
        request_id = self._next_id
        self._next_id += 1
        response = self._post(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": "tools/call",
                "params": {"name": name, "arguments": dict(arguments)},
            },
            timeout,
            on_progress,
        )
        if "error" in response:
            raise MedMLXError(str(_obj(response["error"]).get("message") or f"{name} failed"))
        return _tool_payload(_obj(response.get("result")))

    def list_models(self) -> list[ModelInfo]:
        """All installed models, across server pages."""
        models: list[ModelInfo] = []
        while True:
            page = self.call_tool("list_models", {"limit": 200, "offset": len(models)})
            rows = [_obj(row) for row in _list(page.get("models"))]
            models += [
                ModelInfo(str(r["id"]), str(r.get("task") or ""), str(r.get("summary") or ""))
                for r in rows
                if r.get("id")
            ]
            if not rows or not page.get("has_more"):
                return models

    def start(self, model_id: str, arguments: Mapping[str, object]) -> dict[str, object]:
        """Start a job and return its initial ``JobPayload``."""
        return self.call_tool("run_model", {"model_id": model_id, "arguments": dict(arguments)})

    def wait(
        self,
        job: dict[str, object],
        cancel: threading.Event,
        on_status: Callable[[str], None],
    ) -> JobResult:
        """Poll a started job to the end; cancel the job if ``cancel`` is set."""
        job_id = str(job["job_id"])
        on_status(f"Running {job.get('model_id')} (job {job_id})")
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
        return parse_job(job, "http")


def find_cli(explicit: str = "") -> str:
    """Path of the ``medmlx`` executable: the given path, ``$MEDMLX_CLI``, then ``PATH``."""
    for candidate in (explicit.strip(), os.environ.get("MEDMLX_CLI", "").strip()):
        if candidate:
            if not os.access(candidate, os.X_OK):
                raise MedMLXError(f"MedMLX CLI is not executable: {candidate}")
            return candidate
    found = shutil.which("medmlx")
    if found is None:
        raise MedMLXError(
            "Cannot find the 'medmlx' command. Start the server with "
            "'medmlx serve --http --port 8766' or set the CLI path under Server."
        )
    return found


def run_cli(
    executable: str,
    model_id: str,
    arguments: Mapping[str, object],
    cancel: threading.Event,
    on_status: Callable[[str], None],
) -> JobResult:
    """Run ``medmlx run MODEL --arguments FILE --format json`` and parse the job it prints."""
    with tempfile.TemporaryDirectory(prefix="medmlx-cli-") as scratch:
        args_file = Path(scratch) / "arguments.json"
        args_file.write_text(json.dumps(dict(arguments)), encoding="utf-8")
        proc = subprocess.Popen(
            [
                executable,
                "run",
                model_id,
                "--arguments",
                str(args_file),
                "--format",
                "json",
                "--progress",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        stdout: list[str] = []
        stderr: list[str] = []

        def drain_stdout() -> None:
            stdout.append(cast("IO[str]", proc.stdout).read())

        def drain_stderr() -> None:
            for line in cast("IO[str]", proc.stderr):
                stderr.append(line)
                on_status(_progress_text(line))

        threads = [threading.Thread(target=f, daemon=True) for f in (drain_stdout, drain_stderr)]
        for thread in threads:
            thread.start()
        while True:
            try:
                proc.wait(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                if cancel.is_set():
                    # SIGINT lets medmlx cancel its worker process; terminate if it hangs.
                    proc.send_signal(signal.SIGINT)
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    raise MedMLXCancelledError("The MedMLX run was cancelled") from None
        for thread in threads:
            thread.join()
    if proc.returncode != 0:
        raise MedMLXError("".join(stderr).strip() or f"medmlx exited with code {proc.returncode}")
    return parse_job(_obj(json.loads("".join(stdout))), "cli")


def _progress_text(line: str) -> str:
    """Status text for one ``--progress`` stderr line (a JSON event or plain text)."""
    text = line.strip()
    try:
        event = _obj(json.loads(text))
    except ValueError:
        return text
    return str(event.get("message") or event.get("stage") or text)


def run_model(
    endpoint: str,
    model_id: str,
    arguments: Mapping[str, object],
    cancel: threading.Event,
    on_status: Callable[[str], None],
    *,
    cli_fallback: bool,
    cli_executable: str = "",
) -> JobResult:
    """Run over HTTP; if the server is not running and allowed, run the CLI instead."""
    client = McpHttpClient(endpoint)
    try:
        job = client.start(model_id, arguments)
    except MedMLXConnectionError:
        if not cli_fallback:
            raise
        on_status("Server not reachable; running the medmlx CLI")
        return run_cli(find_cli(cli_executable), model_id, arguments, cancel, on_status)
    return client.wait(job, cancel, on_status)
