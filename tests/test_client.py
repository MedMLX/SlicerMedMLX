"""Client tests against a local HTTP server speaking the wire format of ``medmlx serve --http``."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from MedMLXLib.client import (
    InputOption,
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
    parse_model_details,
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
def _server(tools: dict[str, Tool], bearer: str | None = None) -> Generator[str]:
    """Serve tools/call over SSE (``event: message``) like the real server.

    With ``bearer``, requests without ``Authorization: Bearer <bearer>`` get 401, as from
    ``medmlx serve --http`` after 0.14.
    """

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            if bearer is not None and self.headers["Authorization"] != f"Bearer {bearer}":
                self.send_response(401)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            params = request["params"]
            result = tools[params["name"]](params["arguments"])
            body = json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result})
            data = b""
            token = params.get("_meta", {}).get("progressToken")
            if token is not None:  # like the MCP SDK: progress only for requests with a token
                progress = json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "method": "notifications/progress",
                        "params": {
                            "progressToken": token,
                            "progress": 1,
                            "total": 4,
                            "message": "segmenting",
                        },
                    }
                )
                data += f"event: message\ndata: {progress}\n\n".encode()
            data += f"event: message\ndata: {body}\n\n".encode()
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
    status: list[tuple[str, float | None]] = []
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
            lambda text, fraction: status.append((text, fraction)),
        )
    assert select_mask(result) == ("mask", "/out/mask.nii.gz")
    assert polls[0] == {"job_id": "j1", "wait_seconds": 2.0}
    assert ("segmenting", 0.25) in status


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
        run_model(endpoint, "m", {}, cancel, lambda _t, _f: None)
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


def test_requests_carry_the_server_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    (tmp_path / "medmlx").mkdir()
    (tmp_path / "medmlx" / "mcp-http-token").write_text("secret\n", encoding="utf-8")
    page = _text({"models": [{"id": "a", "task": "segmentation"}], "has_more": False})
    with _server({"list_models": lambda _a: page}, bearer="secret") as endpoint:
        assert [m.id for m in McpHttpClient(endpoint).list_models()] == ["a"]


def test_unreachable_server_raises_connection_error() -> None:
    with pytest.raises(MedMLXConnectionError):
        run_model("127.0.0.1:9", "m", {}, threading.Event(), lambda _t, _f: None)
    assert McpHttpClient("127.0.0.1:9").ping(timeout=0.5) is False


def test_parse_job_failure_includes_hint() -> None:
    payload: dict[str, object] = {
        "state": "failed",
        "error": {"type": "X", "message": "no weights", "hint": "run medmlx setup"},
    }
    with pytest.raises(MedMLXError, match="no weights\nrun medmlx setup"):
        parse_job(payload)


def test_select_mask_prefers_mask_role_and_requires_label_map() -> None:
    meta: dict[str, object] = {"kind": "label_map"}
    result = JobResult({"a": "/a.nii.gz", "mask": "/m.nii.gz"}, {"a": meta, "mask": meta})
    assert select_mask(result) == ("mask", "/m.nii.gz")
    with pytest.raises(MedMLXError):
        select_mask(JobResult({"report": "/r.json"}, {"report": {"kind": "report"}}))


def test_label_infos_skip_background_and_color_deterministically() -> None:
    result = parse_job(_DONE)
    infos = label_infos(result, "mask")
    assert list(infos) == [3]
    assert infos[3].name == "liver"
    assert infos[3].color == color_for_label(3)
    colors = {color_for_label(v) for v in range(1, 120)}
    assert len(colors) == 119


def test_argument_assembly_and_endpoint() -> None:
    assert parse_extra_arguments(' {"ct": true} ') == {"ct": True}
    with pytest.raises(ValueError, match="JSON object"):
        parse_extra_arguments("[1]")
    assert normalize_mcp_url("127.0.0.1:8766") == "http://127.0.0.1:8766/mcp"
    assert normalize_mcp_url("http://h:1/mcp/") == "http://h:1/mcp"


def _parameter(name: str, annotation: str = "PathLike") -> dict[str, object]:
    return {"name": name, "annotation": annotation, "required": True, "description": "d"}


def test_sequences_become_nested_image_arguments() -> None:
    """BraTS reads four MRI sequences through one ``image_paths`` mapping argument."""
    details = parse_model_details(
        {
            "id": "nnunet-brats2021",
            "input_requirements": [
                {
                    "images": {
                        f"image_paths.{seq}": {"modality": "MRI", "sequence": seq}
                        for seq in ("flair", "t1", "t1ce", "t2")
                    },
                    "same_grid": True,
                }
            ],
            "parameters": [
                _parameter("image_paths", "Mapping[str, PathLike]"),
                _parameter("output_dir"),
            ],
            "labels": {"0": "background", "1": "edema", "2": "enhancing"},
        }
    )
    (option,) = details.options
    assert [slot.title for slot in option.images] == ["FLAIR", "T1", "T1CE", "T2"]
    assert details.parameters == ()
    assert details.label_count == 2
    images = {slot.key: f"/{slot.key}.nii.gz" for slot in option.images}
    arguments = build_run_arguments(option, images, "/out", extra={"output_dir": "ignored"})
    assert arguments["image_paths"] == {
        "flair": "/image_paths.flair.nii.gz",
        "t1": "/image_paths.t1.nii.gz",
        "t1ce": "/image_paths.t1ce.nii.gz",
        "t2": "/image_paths.t2.nii.gz",
    }
    assert arguments["output_dir"] == "/out"


def test_alternative_inputs_carry_their_selector_arguments() -> None:
    """SynthSeg reads an MRI, or a CT with ``ct=True``; the CT choice must send ``ct``."""
    details = parse_model_details(
        {
            "id": "synthseg",
            "input_requirements": [
                {"arguments": {"ct": False}, "images": {"image_path": {"modality": "MRI"}}},
                {"arguments": {"ct": True}, "images": {"image_path": {"modality": "CT"}}},
            ],
            "parameters": [_parameter("image_path"), _parameter("output_dir")],
        }
    )
    assert [option.title for option in details.options] == ["MRI", "CT"]
    ct = details.options[1]
    arguments = build_run_arguments(ct, {"image_path": "/ct.nii.gz"}, "/out", extra={"ct": False})
    assert arguments == {"ct": True, "image_path": "/ct.nii.gz", "output_dir": "/out"}


def test_required_text_arguments_and_undeclared_images() -> None:
    """BioMedParse declares no input requirements but needs an image and a prompt."""
    details = parse_model_details(
        {
            "id": "biomedparse-v2",
            "input_requirements": None,
            "parameters": [
                _parameter("image_path"),
                _parameter("prompt", "str | list[str]"),
                _parameter("output_dir"),
            ],
        }
    )
    assert [slot.key for slot in details.options[0].images] == ["image_path"]
    assert [p.name for p in details.parameters] == ["prompt"]
    with pytest.raises(MedMLXError, match="Select a volume"):
        build_run_arguments(InputOption("CT", details.options[0].images), {}, "/out")
