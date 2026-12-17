"""Client tests: a local HTTP server speaking the wire format of ``medmlx serve --http``,
and fake ``medmlx`` executables for the CLI fallback."""

from __future__ import annotations

import json
import stat
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from MedMLXLib.client import (
    JobResult,
    McpHttpClient,
    MedMLXCancelledError,
    MedMLXConnectionError,
    MedMLXError,
    build_run_arguments,
    color_for_label,
    label_infos,
    normalize_mcp_url,
    parse_extra_arguments,
    parse_job,
    run_cli,
    run_model,
    select_mask,
)

Tool = Callable[[dict[str, object]], dict[str, object]]
_DONE: dict[str, object] = {
    "job_id": "j1",
    "model_id": "totalsegmentator",
    "state": "completed",
    "log_tail": "",
    "result": {
        "outputs": {"mask": "/out/mask.nii.gz", "report": "/out/report.json"},
        "artifacts": {
            "mask": {
                "kind": "label_map",
                "coordinate_space": "image_physical",
                "labels": [{"value": 0, "name": "background"}, {"value": 3, "name": "liver"}],
            }
        },
    },
}


def _text(payload: dict[str, object], *, error: bool = False) -> dict[str, object]:
    """A tools/call result as the server sends it: JSON in a text block, no structuredContent."""
    return {"content": [{"type": "text", "text": json.dumps(payload, indent=2)}], "isError": error}


@contextmanager
def _server(tools: dict[str, Tool]) -> Generator[str]:
    """Serve tools/call over SSE (``event: message``) like the real server."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            params = request["params"]
            result = tools[params["name"]](params["arguments"])
            body = json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result})
            progress = json.dumps(
                {
                    "jsonrpc": "2.0",
                    "method": "notifications/progress",
                    "params": {"progress": 1, "message": "segmenting"},
                }
            )
            data = f"event: message\ndata: {progress}\n\nevent: message\ndata: {body}\n\n".encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"127.0.0.1:{httpd.server_port}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()


def test_http_run_polls_to_completion_and_reports_progress() -> None:
    polls: list[dict[str, object]] = []
    status: list[str] = []
    running = {**_DONE, "state": "running", "result": None}

    def get_job(arguments: dict[str, object]) -> dict[str, object]:
        polls.append(arguments)
        return _text(_DONE if len(polls) == 2 else running)

    tools: dict[str, Tool] = {
        "run_model": lambda _a: _text(running),
        "get_job": get_job,
    }
    with _server(tools) as endpoint:
        result = run_model(
            endpoint,
            "totalsegmentator",
            {"image_path": "x"},
            threading.Event(),
            status.append,
            cli_fallback=False,
        )
    assert result.transport == "http"
    assert select_mask(result) == ("mask", "/out/mask.nii.gz")
    assert polls[0] == {"job_id": "j1", "wait_seconds": 2.0}
    assert "segmenting" in status


def test_http_cancel_sends_cancel_job() -> None:
    cancelled: list[object] = []
    running = {**_DONE, "state": "running", "result": None}
    tools: dict[str, Tool] = {
        "run_model": lambda _a: _text(running),
        "cancel_job": lambda a: cancelled.append(a["job_id"]) or _text(running),
    }
    cancel = threading.Event()
    cancel.set()
    with _server(tools) as endpoint, pytest.raises(MedMLXCancelledError):
        run_model(endpoint, "m", {}, cancel, lambda _t: None, cli_fallback=False)
    assert cancelled == ["j1"]


def test_tool_error_text_reaches_the_user() -> None:
    text = "Error executing tool run_model: busy: another run is active\nNext: wait"
    tools: dict[str, Tool] = {
        "run_model": lambda _a: {"content": [{"type": "text", "text": text}], "isError": True}
    }
    with _server(tools) as endpoint, pytest.raises(MedMLXError, match="busy: another run"):
        McpHttpClient(endpoint).start("m", {})


def test_list_models_pages() -> None:
    def list_models(arguments: dict[str, object]) -> dict[str, object]:
        first = arguments["offset"] == 0
        row = {"id": "a" if first else "b", "task": "segmentation", "summary": "s"}
        return _text({"models": [row], "has_more": first})

    with _server({"list_models": list_models}) as endpoint:
        assert [m.id for m in McpHttpClient(endpoint).list_models()] == ["a", "b"]


def test_unreachable_server_raises_connection_error_or_falls_back(tmp_path: Path) -> None:
    unused = "127.0.0.1:9"
    with pytest.raises(MedMLXConnectionError):
        run_model(unused, "m", {}, threading.Event(), lambda _t: None, cli_fallback=False)
    exe = _fake_cli(tmp_path, json.dumps(_DONE), "", 0)
    result = run_model(
        unused,
        "m",
        {},
        threading.Event(),
        lambda _t: None,
        cli_fallback=True,
        cli_executable=str(exe),
    )
    assert result.transport == "cli"


def _fake_cli(directory: Path, stdout: str, stderr: str, code: int, sleep: float = 0) -> Path:
    """An executable that records its argv, prints, and exits like ``medmlx run``."""
    (directory / "stdout.txt").write_text(stdout)
    exe = directory / "medmlx"
    exe.write_text(
        "#!/bin/sh\n"
        f'echo "$@" > "{directory}/argv.txt"\n'
        + (f"exec sleep {sleep}\n" if sleep else "")
        + f"echo '{stderr}' >&2\n"
        f'cat "{directory}/stdout.txt"\n'
        f"exit {code}\n"
    )
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return exe


def test_cli_run_passes_arguments_file_and_parses_large_output(tmp_path: Path) -> None:
    big = {**_DONE, "log_tail": "x" * 500_000}  # larger than a pipe buffer
    exe = _fake_cli(tmp_path, json.dumps(big), '{"message": "stage one"}', 0)
    status: list[str] = []
    result = run_cli(
        str(exe), "totalsegmentator", {"image_path": "a b.nii.gz"}, threading.Event(), status.append
    )
    argv = (tmp_path / "argv.txt").read_text().split()
    assert argv[:2] == ["run", "totalsegmentator"]
    assert argv[argv.index("--format") + 1] == "json"
    assert len(result.log_tail) == 500_000
    assert "stage one" in status


def test_cli_failure_surfaces_stderr(tmp_path: Path) -> None:
    exe = _fake_cli(tmp_path, "", "medmlx: image_path not found: x", 1)
    with pytest.raises(MedMLXError, match="image_path not found"):
        run_cli(str(exe), "m", {}, threading.Event(), lambda _t: None)


def test_cli_cancel_interrupts_process(tmp_path: Path) -> None:
    exe = _fake_cli(tmp_path, "", "", 0, sleep=30)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(MedMLXCancelledError):
        run_cli(str(exe), "m", {}, cancel, lambda _t: None)


def test_parse_job_failure_includes_hint() -> None:
    payload: dict[str, object] = {
        "state": "failed",
        "error": {"type": "X", "message": "no weights", "hint": "run medmlx setup"},
    }
    with pytest.raises(MedMLXError, match="no weights\nrun medmlx setup"):
        parse_job(payload, "http")


def test_select_mask_prefers_mask_role_and_requires_label_map() -> None:
    meta: dict[str, object] = {"kind": "label_map"}
    result = JobResult("http", {"a": "/a.nii.gz", "mask": "/m.nii.gz"}, {"a": meta, "mask": meta})
    assert select_mask(result) == ("mask", "/m.nii.gz")
    with pytest.raises(MedMLXError):
        select_mask(JobResult("http", {"report": "/r.json"}, {"report": {"kind": "report"}}))


def test_label_infos_skip_background_and_color_deterministically() -> None:
    result = parse_job(_DONE, "http")
    infos = label_infos(result, "mask")
    assert list(infos) == [3]
    assert infos[3].name == "liver"
    assert infos[3].color == color_for_label(3)
    colors = {color_for_label(v) for v in range(1, 120)}
    assert len(colors) == 119


def test_argument_assembly_and_endpoint() -> None:
    assert build_run_arguments("i.nii.gz", "out", {"mode": "fast", "image_path": "bad"}) == {
        "mode": "fast",
        "image_path": "i.nii.gz",
        "output_dir": "out",
    }
    assert parse_extra_arguments(' {"ct": true} ') == {"ct": True}
    with pytest.raises(ValueError, match="JSON object"):
        parse_extra_arguments("[1]")
    assert normalize_mcp_url("127.0.0.1:8766") == "http://127.0.0.1:8766/mcp"
    assert normalize_mcp_url("http://h:1/mcp/") == "http://h:1/mcp"
