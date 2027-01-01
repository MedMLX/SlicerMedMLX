"""Client tests against a local HTTP server speaking the wire format of ``medmlx serve --http``."""

from __future__ import annotations

import json
import socketserver
import threading
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from MedMLXLib.client import (
    DetectionBox,
    ImageSlot,
    InputOption,
    JobResult,
    McpHttpClient,
    MedMLXCancelledError,
    MedMLXConnectionError,
    MedMLXError,
    ModelReadinessInfo,
    RunCheckResult,
    RuntimeInfo,
    SessionInfo,
    Status,
    build_run_arguments,
    color_for_label,
    extract_artifacts,
    label_infos,
    matches_acquisition,
    medsam2_prompt_args,
    nninteractive_batch_args,
    nninteractive_box_args,
    nninteractive_point_args,
    normalize_mcp_url,
    parse_detections_file,
    parse_extra_arguments,
    parse_job,
    parse_model_details,
    run_model,
    sam3_prompt_args,
    select_mask,
    vista3d_prompt_args,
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
    ``medmlx serve --http``.
    """

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            if bearer is not None and self.headers["Authorization"] != f"Bearer {bearer}":
                self.send_response(401)
                self.send_header(
                    "WWW-Authenticate",
                    'Bearer resource_metadata="http://127.0.0.1/.well-known/oauth-protected-resource/mcp"',
                )
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            method = request["method"]
            if method == "initialize":
                result: dict[str, object] = {
                    "serverInfo": {"name": "medmlx", "version": "0.18.0"},
                    "instructions": "Path arguments outside this root are rejected.",
                }
            elif method == "tools/list":
                result = {
                    "tools": [{"name": n} for n in ("run_model", "get_job", "describe_model")]
                }
            else:
                params = request["params"]
                result = tools[params["name"]](params["arguments"])
            params = request.get("params", {})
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


@contextmanager
def _raw_server(reply: bytes) -> Generator[tuple[str, list[bytes]]]:
    """Answer every request with ``reply`` and close; yield the address and request headers."""
    received: list[bytes] = []

    class Handler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            headers = b""
            length = 0
            while (line := self.rfile.readline()) not in (b"\r\n", b""):
                headers += line
                if line.lower().startswith(b"content-length:"):
                    length = int(line.split(b":")[1])
            self.rfile.read(length)
            received.append(headers)
            self.wfile.write(reply)

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"127.0.0.1:{server.server_address[1]}", received
        finally:
            server.shutdown()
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
    cancel = threading.Event()

    def start(_arguments: dict[str, object]) -> dict[str, object]:
        cancel.set()
        return _text(running)

    tools: dict[str, Tool] = {
        "run_model": start,
        "cancel_job": lambda a: cancelled.append(a["job_id"]) or _text(running),
    }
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


def test_list_models_reads_replacement_and_species() -> None:
    rows: list[dict[str, object]] = [
        {"id": "old", "superseded_by": " new "},
        {"id": "new", "superseded_by": " ", "species": None},
        {"id": "micro-ct", "species": " Mouse "},
    ]
    page = _text({"models": rows, "has_more": False})
    with _server({"list_models": lambda _a: page}) as endpoint:
        models = McpHttpClient(endpoint).list_models()
    assert [(m.superseded_by, m.species) for m in models] == [
        ("new", "human"),
        (None, "human"),
        (None, "mouse"),
    ]


def test_requests_carry_the_server_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    (tmp_path / "medmlx").mkdir()
    (tmp_path / "medmlx" / "mcp-http-token").write_text("secret\n", encoding="utf-8")
    page = _text({"models": [{"id": "a", "task": "segmentation"}], "has_more": False})
    with _server({"list_models": lambda _a: page}, bearer="secret") as endpoint:
        client = McpHttpClient(endpoint)
        assert client.ping() is True
        assert [m.id for m in client.list_models()] == ["a"]


@pytest.mark.parametrize(
    "reply",
    [
        b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: 2\r\n\r\nhi",
        b'HTTP/1.1 401 Unauthorized\r\nWWW-Authenticate: Basic realm="x"\r\n'
        b"Content-Length: 0\r\n\r\n",
        b'HTTP/1.1 401 Unauthorized\r\nWWW-Authenticate: Bearer realm="other"\r\n'
        b"Content-Length: 0\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 55\r\n\r\n"
        b'{"jsonrpc":"2.0","id":1,"result":{"tools":[{"name":[]}]}}',
    ],
    ids=["html", "basic-401", "non-mcp-bearer-401", "malformed-tool-name"],
)
def test_ping_never_sends_token_to_unrecognized_listeners(
    reply: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    (tmp_path / "medmlx").mkdir()
    (tmp_path / "medmlx" / "mcp-http-token").write_text("secret\n", encoding="utf-8")
    with _raw_server(reply) as (endpoint, received):
        assert McpHttpClient(endpoint).ping() is False
    assert len(received) == 1
    assert b"secret" not in received[0]
    assert b"authorization:" not in received[0].lower()


def test_wait_cancels_job_when_poll_returns_malformed_state() -> None:
    cancelled: list[object] = []
    tools: dict[str, Tool] = {
        "get_job": lambda _a: _text({"job_id": "j1"}),
        "cancel_job": lambda a: cancelled.append(a["job_id"]) or _text(_DONE),
    }
    with (
        _server(tools) as endpoint,
        pytest.raises(MedMLXError, match="Unexpected MedMLX job state"),
    ):
        McpHttpClient(endpoint).wait(
            {"job_id": "j1", "state": "running"}, threading.Event(), lambda _t, _f: None
        )
    assert cancelled == ["j1"]


def test_unreachable_server_raises_connection_error() -> None:
    with pytest.raises(MedMLXConnectionError):
        run_model("127.0.0.1:9", "m", {}, threading.Event(), lambda _t, _f: None)
    assert McpHttpClient("127.0.0.1:9").ping(timeout=0.5) is False


@pytest.mark.parametrize(
    "reply",
    [
        b"\x00\xffnot http\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n\r\n<html>hello</html>",
        b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 99\r\n\r\n{"a',
        b"HTTP/1.1 500 Error\r\nContent-Length: 99\r\n\r\ncut",
        b"",
    ],
    ids=["garbage", "html", "truncated", "truncated-error", "closed"],
)
def test_ping_rejects_other_programs_on_the_port(reply: bytes) -> None:
    with _raw_server(reply) as (endpoint, received):
        assert McpHttpClient(endpoint).ping() is False
    assert len(received) == 1


def test_stream_cut_before_the_reply_is_a_connection_error() -> None:
    reply = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\nevent: message\r\n"
    with _raw_server(reply) as (endpoint, _), pytest.raises(MedMLXConnectionError):
        McpHttpClient(endpoint).describe("m")


@pytest.mark.parametrize("code", [302, 307])
def test_redirects_never_receive_the_token(
    code: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    (tmp_path / "medmlx").mkdir()
    (tmp_path / "medmlx" / "mcp-http-token").write_text("secret", encoding="utf-8")
    with _raw_server(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}") as (target, leaked):
        redirect = f"HTTP/1.1 {code} Moved\r\nLocation: http://{target}/\r\n\r\n".encode()
        with (
            _raw_server(redirect) as (endpoint, received),
            pytest.raises(MedMLXError, match=f"HTTP {code}"),
        ):
            McpHttpClient(endpoint).describe("m")
    assert b"Authorization: Bearer secret" in received[0]
    assert leaked == []


class _ScriptedClient(McpHttpClient):
    """Replays ``get_job`` outcomes and records every tool call; no server."""

    def __init__(self, polls: list[dict[str, object] | MedMLXError]) -> None:
        super().__init__()
        self.polls = polls
        self.calls: list[str] = []

    def call_tool(
        self,
        name: str,
        arguments: Mapping[str, object],
        *,
        timeout: float = 30.0,
        on_progress: Status | None = None,
    ) -> dict[str, object]:
        assert arguments["job_id"] == "j1"
        self.calls.append(name)
        if name == "cancel_job":
            raise MedMLXConnectionError("cancel also failed")
        reply = self.polls.pop(0)
        if isinstance(reply, MedMLXError):
            raise reply
        return reply


def _wait(client: McpHttpClient) -> JobResult:
    job: dict[str, object] = {"job_id": "j1", "state": "running"}
    return client.wait(job, threading.Event(), lambda _t, _f: None)


def test_wait_survives_dropped_polls(monkeypatch: pytest.MonkeyPatch) -> None:
    """The retry budget covers consecutive failures, so a good poll restores it."""
    monkeypatch.setattr("MedMLXLib.client._RETRY_SECONDS", 0.0)
    lost = MedMLXConnectionError("dropped")
    running: dict[str, object] = {"job_id": "j1", "state": "running"}
    client = _ScriptedClient([lost, lost, lost, running, lost, lost, lost, _DONE])
    assert select_mask(_wait(client))[0] == "mask"
    assert client.calls == ["get_job"] * 8


@pytest.mark.parametrize(
    ("error", "polls"), [(MedMLXConnectionError("gone"), 4), (MedMLXError("unknown job"), 1)]
)
def test_wait_cancels_the_job_when_polling_fails(
    error: MedMLXError, polls: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("MedMLXLib.client._RETRY_SECONDS", 0.0)
    client = _ScriptedClient([error] * polls)
    with pytest.raises(MedMLXError) as raised:
        _wait(client)
    assert raised.value is error  # not the failure of the cancel call
    assert client.calls == ["get_job"] * polls + ["cancel_job"]


def test_mirroring_status_distinguishes_no_flips_from_missing_metadata() -> None:
    assert parse_job(_DONE).mirroring_used is None
    for axes, expected in [([], False), ([0, 1], True), (None, None)]:
        payload = {**_DONE, "result": {"details": {"mirroring_axes": axes}}}
        assert parse_job(payload).mirroring_used is expected


def test_parse_job_failure_includes_hint() -> None:
    payload: dict[str, object] = {
        "state": "failed",
        "error": {"type": "X", "message": "no weights", "hint": "run medmlx setup"},
    }
    with pytest.raises(MedMLXError, match="no weights\nrun medmlx setup"):
        parse_job(payload)


def test_parse_job_failure_ends_with_the_worker_log_once() -> None:
    payload: dict[str, object] = {
        "state": "failed",
        "error": {"message": "worker exited with code -9"},
        "log_tail": "\nMetal: out of memory\n",
    }
    with pytest.raises(MedMLXError) as raised:
        parse_job(payload)
    assert str(raised.value) == "worker exited with code -9\nMetal: out of memory"
    payload["error"] = {"message": "failed: Metal: out of memory"}
    with pytest.raises(MedMLXError) as raised:
        parse_job(payload)
    assert str(raised.value) == "failed: Metal: out of memory"


def test_select_mask_prefers_mask_role_and_requires_label_map() -> None:
    meta: dict[str, object] = {"kind": "label_map"}
    result = JobResult({"a": "/a.nii.gz", "mask": "/m.nii.gz"}, {"a": meta, "mask": meta})
    assert select_mask(result) == ("mask", "/m.nii.gz")
    with pytest.raises(MedMLXError):
        select_mask(JobResult({"report": "/r.json"}, {"report": {"kind": "report"}}))


def test_biomedparse_prefers_physical_prompt_labels_over_arrays_and_instances() -> None:
    label: dict[str, object] = {"kind": "label_map", "coordinate_space": "image_physical"}
    archive: dict[str, object] = {"kind": "label_map", "coordinate_space": "pixel"}
    result = JobResult(
        {
            "mask": "segmentation.npz",
            "instances_nifti": "instances.nii.gz",
            "mask_nifti": "segmentation.nii.gz",
        },
        {"mask": archive, "instances_nifti": label, "mask_nifti": label},
    )
    assert select_mask(result) == ("mask_nifti", "segmentation.nii.gz")
    masks = extract_artifacts(result, "biomedparse-v2").masks
    assert [m.role for m in masks] == ["mask_nifti", "instances_nifti"]
    assert masks[0].is_primary and not any(m.is_npz_masks for m in masks)
    with pytest.raises(MedMLXError):
        select_mask(JobResult({"mask": "segmentation.npz"}, {"mask": archive}))


def test_biomedparse_pixel_masks_use_the_prompt_archive() -> None:
    result = JobResult(
        {"mask": "segmentation.npz", "probabilities": "probabilities.npz"},
        {"mask": {"kind": "binary_mask", "labels": [{"value": 1, "name": "liver"}]}},
    )
    (mask,) = extract_artifacts(result, "biomedparse-v2").masks
    assert mask.is_primary and mask.is_npz_masks and not mask.is_npy_instances
    assert mask.path == "segmentation.npz" and mask.labels[1].name == "liver"


def test_label_infos_skip_background_and_color_deterministically() -> None:
    result = parse_job(_DONE)
    infos = label_infos(result, "mask")
    assert list(infos) == [3]
    assert infos[3].name == "liver"
    assert infos[3].color == color_for_label(3, "liver")
    colors = {color_for_label(v) for v in range(1, 120)}
    assert len(colors) == 119


def test_argument_assembly_and_endpoint() -> None:
    assert parse_extra_arguments(' {"ct": true} ') == {"ct": True}
    with pytest.raises(ValueError, match="JSON object"):
        parse_extra_arguments("[1]")
    assert normalize_mcp_url("127.0.0.1:8766") == "http://127.0.0.1:8766/mcp"
    assert normalize_mcp_url("http://localhost:1/mcp/") == "http://localhost:1/mcp"
    assert normalize_mcp_url("[::1]:8766") == "http://[::1]:8766/mcp"
    assert McpHttpClient("LOCALHOST:8766").url.lower() == "http://localhost:8766/mcp"


@pytest.mark.parametrize(
    "host",
    [
        "example.org",
        "localhost.example.org",
        "192.168.1.3",
        "[2001:db8::1]",
        "localhost@remote.test",
        "remote.test@localhost",
    ],
)
def test_client_rejects_non_loopback_endpoints(host: str) -> None:
    with pytest.raises(ValueError, match="loopback"):
        McpHttpClient(f"http://{host}:8766/mcp")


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
    assert details.single_label is None
    single = parse_model_details({"labels": {"0": "background", "1": "rib_fracture"}})
    assert single.label_count == 1
    assert single.single_label == "rib fracture"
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


def test_sequence_slots_distinguish_repeated_contrast_acquisitions() -> None:
    details = parse_model_details(
        {
            "input_requirements": [
                {
                    "images": {
                        "image_paths.baseline": {"sequence": "t1"},
                        "image_paths.post1": {"sequence": "t1ce"},
                        "image_paths.post2": {"sequence": "t1ce"},
                    }
                }
            ]
        }
    )
    assert [slot.title for slot in details.options[0].images] == ["Baseline", "Post1", "Post2"]


def test_alternative_inputs_distinguish_region_sequence_and_phase() -> None:
    details = parse_model_details(
        {
            "input_requirements": [
                {"images": {"image_path": {"modality": "MRI"}}, "arguments": {"modality": region}}
                for region in ("MRI_BODY", "MRI_BRAIN")
            ]
            + [
                {"images": {"image_path": {"modality": "MRI", "sequence": "t2"}}},
                {"images": {"image_path": {"modality": "CT", "phase": "portal_venous"}}},
            ]
        }
    )
    assert [o.title for o in details.options] == [
        "MRI body",
        "MRI brain",
        "MRI T2",
        "CT portal venous",
    ]
    brain = build_run_arguments(details.options[1], {"image_path": "scan.nii.gz"}, "out")
    assert brain["modality"] == "MRI_BRAIN"


def test_cancel_during_final_poll_discards_completed_mask() -> None:
    cancel = threading.Event()

    def finish(_arguments: dict[str, object]) -> dict[str, object]:
        cancel.set()
        return _text(_DONE)

    with _server({"get_job": finish}) as endpoint, pytest.raises(MedMLXCancelledError):
        McpHttpClient(endpoint).wait(
            {"job_id": "j1", "state": "running"}, cancel, lambda _t, _f: None
        )


def test_cancel_while_connecting_does_not_submit_a_job() -> None:
    submitted: list[dict[str, object]] = []
    cancel = threading.Event()
    cancel.set()
    tools: dict[str, Tool] = {"run_model": lambda args: submitted.append(args) or _text(_DONE)}
    with _server(tools) as endpoint, pytest.raises(MedMLXCancelledError):
        run_model(endpoint, "m", {}, cancel, lambda _t, _f: None)
    assert not submitted


def test_t1_selection_excludes_contrast_enhanced_names() -> None:
    names = [
        "case_T1-CE",
        "T1ce_case",
        "case_T1_post.nii.gz",
        "T1 GAD",
        "t1_gadolinium",
        "case_T1.nii.gz",
    ]
    assert [n for n in names if matches_acquisition(n, "T1")] == ["case_T1.nii.gz"]
    assert [n for n in names if matches_acquisition(n, "T1CE")] == ["T1ce_case"]


def test_required_scan_paths_keep_volume_selectors_without_requirements() -> None:
    details = parse_model_details(
        {"parameters": [_parameter("ct_path"), _parameter("pet_path"), _parameter("weights_path")]}
    )
    assert [slot.key for slot in details.options[0].images] == ["ct_path", "pet_path"]
    assert [p.name for p in details.parameters] == ["weights_path"]


def test_generic_nnunet_takes_one_image_and_a_local_model_folder() -> None:
    details = parse_model_details(
        {
            "id": "nnunet",
            "parameters": [
                _parameter("weights_path"),
                {**_parameter("image_path"), "required": False},
                {**_parameter("image_paths"), "required": False},
            ],
        }
    )
    assert [p.name for p in details.parameters] == ["weights_path"]
    option = details.options[0]
    assert [slot.key for slot in option.images] == ["image_path"]
    arguments = build_run_arguments(
        option, {"image_path": "scan.nii.gz"}, "out", {"weights_path": "model"}
    )
    assert arguments == {"image_path": "scan.nii.gz", "weights_path": "model", "output_dir": "out"}


def test_sam3_uses_the_image_and_imports_its_union_instead_of_the_instance_stack() -> None:
    details = parse_model_details(
        {
            "id": "sam3",
            "parameters": [
                {**_parameter(name), "required": False}
                for name in ("image_path", "video_path", "weights_path")
            ],
        }
    )
    option = details.options[0]
    assert [s.key for s in option.images] == ["image_path"]
    args = build_run_arguments(option, {"image_path": "frame.png"}, "out", extra={"prompt": "tool"})
    assert args["save_union_mask"] is True
    assert args["prompt"] == "tool"
    meta: dict[str, object] = {"kind": "binary_mask", "coordinate_space": "pixel"}
    result = JobResult(
        {"mask": "masks.npy", "union_mask": "union_mask.png"},
        {"mask": meta, "union_mask": meta},
    )
    assert select_mask(result) == ("union_mask", "union_mask.png")


@pytest.mark.parametrize("default", [True, False])
def test_mirroring_is_opt_in_for_models_that_advertise_it(default: bool) -> None:
    model = parse_model_details(
        {
            "id": "example",
            "parameters": [
                _parameter("image_path"),
                {"name": "use_mirroring", "required": False, "default": default},
            ],
        }
    )
    assert model.supports_mirroring
    assert model.run_options("") == {"use_mirroring": False}
    assert model.run_options('{"fold": 1}', mirroring=True) == {"fold": 1, "use_mirroring": True}
    assert model.run_options('{"use_mirroring": false}') == {"use_mirroring": False}
    assert model.run_options('{"use_mirroring": true}') == {"use_mirroring": True}
    with pytest.raises(ValueError, match="true or false"):
        model.run_options('{"use_mirroring": "false"}')


def test_only_optional_boolean_mirroring_gets_a_checkbox() -> None:
    for parameter in (_parameter("use_mirroring", "bool"), {"name": "use_mirroring", "default": 1}):
        model = parse_model_details({"parameters": [parameter]})
        assert not model.supports_mirroring


def test_other_models_never_receive_a_mirroring_argument() -> None:
    model = parse_model_details({"parameters": [_parameter("image_path")]})
    assert not model.supports_mirroring
    assert model.run_options('{"mode": "fast"}', mirroring=True) == {"mode": "fast"}
    with pytest.raises(ValueError, match="use_mirroring"):
        model.run_options('{"use_mirroring": true}')


@pytest.mark.parametrize("model", ["unigradicon", "multigradicon"])
def test_registration_options_leave_modality_controls_to_the_panel(model: str) -> None:
    details = parse_model_details(
        {
            "id": model,
            "task": "correspondence",
            "setup_supported": True,
            "cohort": "runner:load",
            "parameters": [
                _parameter(key)
                for key in ("moving_path", "fixed_path", "moving_modality", "fixed_modality")
            ],
            "input_requirements": [
                {
                    "images": {"moving_path": {"modality": "CT"}, "fixed_path": {"modality": "CT"}},
                    "arguments": {"moving_modality": "ct", "fixed_modality": "ct"},
                }
            ],
        }
    )
    assert details.task == "correspondence" and details.cohort_supported and details.setup_supported
    assert details.options[0].images == (
        ImageSlot("moving_path", "Moving", ""),
        ImageSlot("fixed_path", "Fixed", ""),
    )
    assert details.options[0].arguments == {}
    assert [p.name for p in details.parameters] == ["moving_modality", "fixed_modality"]
    assert details.optional_image_slots == (
        ImageSlot("moving_segmentation_path", "Moving mask", ""),
    )


def test_optional_workflow_inputs_and_interactive_masks() -> None:
    measure = parse_model_details({"id": "measure", "task": "workflow"})
    assert measure.options[0].images == (ImageSlot("image_path", "Scan", ""),)
    assert measure.optional_image_slots == (ImageSlot("mask_path", "Existing mask", ""),)
    compare = parse_model_details({"id": "compare-scans", "task": "workflow"})
    assert compare.options[0].images == (
        ImageSlot("baseline_path", "Baseline", ""),
        ImageSlot("followup_path", "Follow-up", ""),
    )
    medsam = parse_model_details({"id": "medsam2"})
    assert medsam.supports_2d and not medsam.uses_pixels
    assert medsam.optional_image_slots[0].key == "prompt_mask_path"
    nn = parse_model_details({"id": "nninteractive"})
    assert nn.optional_image_slots[0].key == "initial_mask_path"


def test_artifact_import_groups_all_roles_and_reads_reports(tmp_path: Path) -> None:
    report = tmp_path / "report.txt"
    report.write_text("Measurements", encoding="utf-8")
    labels: dict[str, object] = {"kind": "label_map", "labels": [{"value": 1, "name": "liver"}]}
    masks = [
        "lobes",
        "regrouped",
        "region_Lesion",
        "instances_nifti",
        "warped_segmentation",
        "baseline_mask",
        "followup_mask",
        "mask_nifti",
    ]
    result = JobResult(
        {
            **{role: role + ".nii.gz" for role in masks},
            "mask": "mask.npz",
            "report": str(report),
            "warped_moving": "warp.nii.gz",
            "aligned_baseline": "base.nii",
            "posteriors": "post.nii.gz",
            "probabilities": "probs.npz",
            "displacement_field": "field.nii.gz",
            "other": "other.csv",
            "measurements_csv": "measurements.csv",
            "warp": "displacement.nii",
            "matrix": "matrix.npy",
            "detections": "nodules.json",
        },
        {
            **dict.fromkeys(masks, labels),
            "mask": labels,
            "warp": {"kind": "transform"},
            "matrix": {"kind": "transform"},
        },
    )
    artifacts = extract_artifacts(result)
    assert [m.role for m in artifacts.masks] == ["mask_nifti", *masks[:-1]]
    assert [m.role for m in artifacts.masks if m.is_primary] == ["mask_nifti"]
    term = artifacts.masks[0].labels[1].terminology
    assert term is not None and term.type_meaning == "Liver"
    assert [v.role for v in artifacts.volumes] == [
        "warped_moving",
        "aligned_baseline",
        "posteriors",
    ]
    assert [t.role for t in artifacts.transforms] == ["displacement_field", "warp"]
    assert [t.role for t in artifacts.tables] == ["other", "measurements_csv"]
    assert artifacts.detections_path == "nodules.json"
    assert artifacts.report_text == "Measurements"


def test_report_errors_do_not_hide_masks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    report = tmp_path / "report.txt"
    report.write_bytes(b"scan \xff")
    job = JobResult({"report": str(report), "mask": "mask.nii.gz"}, {})
    artifacts = extract_artifacts(job)
    assert artifacts.report_text == "scan \ufffd" and artifacts.masks[0].is_primary

    def unreadable(*args: object, **kwargs: object) -> str:
        raise PermissionError

    monkeypatch.setattr(Path, "read_text", unreadable)
    artifacts = extract_artifacts(job)
    assert artifacts.report_text is None and artifacts.masks[0].is_primary


def test_sam_instances_are_separate_from_the_primary_union_and_physical_boxes() -> None:
    meta: dict[str, object] = {"kind": "binary_mask", "coordinate_space": "pixel"}
    artifacts = extract_artifacts(
        JobResult(
            {"mask": "masks.npy", "union_mask": "union.png", "detections": "prediction.json"},
            {"mask": meta, "union_mask": meta},
        ),
        "sam3",
    )
    union, stack = artifacts.masks
    assert union.is_primary and not union.is_npy_instances
    assert stack.is_npy_instances and not stack.is_primary
    assert artifacts.detections_path is None


def test_detections_already_use_world_ras(tmp_path: Path) -> None:
    path = tmp_path / "detections.json"
    data: dict[str, object] = {
        "schema_version": "medmlx.detections.v1",
        "coordinate_convention": "nifti_ras",
        "coordinate_space": "image_physical",
        "box_mode": "cccwhd",
        "units": "mm",
        "classes": {"0": "nodule"},
        "detections": [{"box": [-7, 4, 0, 2, 3, 4], "score": 0.8, "label": 0}],
    }
    path.write_text(json.dumps(data))
    assert parse_detections_file(path) == [DetectionBox((-7, 4, 0), (2, 3, 4), 0.8, "nodule")]
    path.write_text(json.dumps({**data, "coordinate_convention": "dicom_patient_lps"}))
    with pytest.raises(MedMLXError, match="RAS"):
        parse_detections_file(path)
    path.write_text(json.dumps({**data, "detections": [{"box": [1, 2, 3, 4], "score": 1}]}))
    with pytest.raises(MedMLXError, match="detection 0"):
        parse_detections_file(path)


def test_nninteractive_session_and_batch_coordinates() -> None:
    assert nninteractive_point_args([3, 2, 1], False, "out", image_path="scan.nii") == {
        "point": [3, 2, 1],
        "label": 0,
        "output_dir": "out",
        "overwrite": True,
        "image_path": "scan.nii",
    }
    assert nninteractive_box_args((1, 4, 3), (8, 4, 5), True, "out") == {
        "box": [[1, 9], [4, 5], [3, 6]],
        "label": 1,
        "output_dir": "out",
        "overwrite": True,
    }
    with pytest.raises(ValueError, match="single-slice"):
        nninteractive_box_args((1, 2, 3), (4, 5, 6), True, "out")
    assert nninteractive_batch_args([(5, 6, 7, 1)]) == {
        "points_voxels": [[5, 6, 7]],
        "point_labels": [1],
    }
    assert nninteractive_batch_args(
        [(1, 2, 3, 0)], [((1, 9), (4, 5), (3, 6), 1)], [("s.nii", 1)], [("l.nii", 0)]
    ) == {
        "prompts": [
            {"point": [1, 2, 3], "label": 0},
            {"box": [[1, 9], [4, 5], [3, 6]], "label": 1},
            {"scribble_path": "s.nii", "label": 1},
            {"lasso_path": "l.nii", "label": 0},
        ]
    }


def test_pixel_normalized_and_voxel_prompts() -> None:
    assert medsam2_prompt_args(points_xy=[(40, 10, 1)], box_xyxy=(4, 5, 7, 8), frame_index=13) == {
        "points_xy_pixels": [[40, 10]],
        "point_labels": [1],
        "box_xyxy_pixels": [4, 5, 7, 8],
        "frame_index": 13,
    }
    assert vista3d_prompt_args([(7, 8, 9, 3)]) == {
        "interactive": True,
        "points": [[7, 8, 9]],
        "point_labels": [3],
    }
    assert sam3_prompt_args(
        width=200,
        height=50,
        points_xy=[(100, 10, True), (40, 20, False)],
        box_xyxy=(20, 5, 60, 15),
        box_label=False,
    ) == {
        "point_xy_normalized": [[0.5, 0.2], [0.2, 0.4]],
        "point_label": [True, False],
        "box_cxcywh_normalized": [0.2, 0.2, 0.2, 0.2],
        "box_label": False,
    }
    with pytest.raises(ValueError):
        sam3_prompt_args(width=0, height=5)


def test_runtime_readiness_preflight_and_setup() -> None:
    calls: list[dict[str, object]] = []

    def readiness(args: dict[str, object]) -> dict[str, object]:
        calls.append(args)
        first = args["offset"] == 0
        return _text(
            {
                "has_more": first,
                "models": [
                    {
                        "id": "a" if first else "b",
                        "runtime_ready": first,
                        "weights": {"source": "download"},
                        "reason": None if first else "blocked",
                        "setup_hint": "install",
                        "memory": {
                            "fits": False,
                            "effective_peak_memory_gb": 11,
                            "available_gb": 8,
                            "peak_memory_gb": 7,
                        },
                    }
                ],
            }
        )

    def listing(args: dict[str, object]) -> dict[str, object]:
        calls.append(args)
        return _text({"models": [{"id": "a", "task": "workflow"}]})

    tools: dict[str, Tool] = {
        "list_models": listing,
        "runtime_info": lambda _: _text(
            {
                "root": "/root",
                "packages": {"medmlx-core": "0.3.15"},
                "mlx": {"usable": True, "device_info": {"device_name": "Apple test GPU"}},
                "memory": {"total_gb": 16, "available_gb": 8},
            }
        ),
        "model_readiness": readiness,
        "check_run": lambda _: _text({"run_ready": None, "reason": "Unconfirmed SUV"}),
        "setup_model": lambda _: _text({"state": "running", "job_id": "j1"}),
        "get_job": lambda _: _text({"state": "completed", "job_id": "j1", "result": {}}),
    }
    with _server(tools) as endpoint:
        client = McpHttpClient(endpoint)
        assert client.has_model("a")
        assert "task" not in calls.pop()
        assert client.runtime_info() == RuntimeInfo(
            "/root", "0.18.0", True, "Apple test GPU", 16, 8, True
        )
        rows = client.model_readiness(["a", "b"])
        assert calls == [
            {"full": True, "limit": 200, "offset": offset, "model_ids": ["a", "b"]}
            for offset in range(2)
        ]
        assert rows["a"] == ModelReadinessInfo("a", True, "download", False, 11, 8, None, "install")
        assert rows["b"].reason == "blocked"
        assert client.check_run("a", {}) == RunCheckResult(None, "Unconfirmed SUV")
        assert client.setup_model("a", threading.Event(), lambda _t, _f: None) == JobResult({}, {})


def test_interactive_session_round_trip_and_output_errors() -> None:
    calls: list[dict[str, object]] = []

    def step(args: dict[str, object]) -> dict[str, object]:
        calls.append(args)
        if args["method"] == "run":
            return _text(
                {
                    "ok": True,
                    "result": {
                        "outputs": {"mask": "out.nii"},
                        "artifacts": {"mask": {"kind": "binary_mask"}},
                        "details": {"mirroring_axes": []},
                    },
                }
            )
        if args["method"] == "refine":
            return _text({"ok": True, "outputs_error": "publication failed"})
        return _text({"ok": False, "error": {"message": "bad step", "hint": "choose run"}})

    tools: dict[str, Tool] = {
        "open_session": lambda _: _text(
            {
                "session_id": "s",
                "job_id": "j",
                "model_id": "m",
                "methods": ["run", "refine"],
                "load_seconds": 2,
                "idle_timeout_seconds": 120,
            }
        ),
        "session_step": step,
        "close_session": lambda args: _text({"session_id": args["session_id"], "closed": True}),
    }
    with _server(tools) as endpoint:
        client = McpHttpClient(endpoint)
        session = client.open_session("m", {"precision": "fp32"}, idle_timeout_seconds=120)
        assert session == SessionInfo("s", "j", "m", ("run", "refine"), 2, 120)
        result = client.session_step(session.session_id, arguments={"image_path": "scan.nii"})
        assert calls == [
            {"session_id": "s", "method": "run", "arguments": {"image_path": "scan.nii"}}
        ]
        assert result == JobResult(
            {"mask": "out.nii"}, {"mask": {"kind": "binary_mask"}}, mirroring_used=False
        )
        with pytest.raises(MedMLXError, match="bad step\nchoose run"):
            client.session_step("s", "unsupported")
        with pytest.raises(MedMLXError, match="publication failed"):
            client.session_step("s", "refine")
        client.close_session("s")
    with pytest.raises(MedMLXError, match="publication failed"):
        parse_job({"state": "completed", "outputs_error": "publication failed"})


def test_measure_existing_mask_with_or_without_intensity_scan() -> None:
    option = parse_model_details({"id": "measure"}).options[0]
    assert build_run_arguments(
        option, {"mask_path": "labels.nii"}, "out", extra={"mode": "fast"}
    ) == {
        "mask_path": "labels.nii",
        "output_dir": "out",
    }
    assert build_run_arguments(
        option, {"image_path": "scan.nii"}, "out", {"mask_path": "labels.nii"}
    ) == {
        "image_path": "scan.nii",
        "mask_path": "labels.nii",
        "output_dir": "out",
    }
    with pytest.raises(MedMLXError, match="Scan"):
        build_run_arguments(option, {}, "out")


def test_manual_weights_do_not_imply_automatic_setup() -> None:
    assert not parse_model_details({"id": "nnunet", "requires_weights": True}).setup_supported


def test_mask_priority_when_output_metadata_is_missing() -> None:
    result = JobResult({"instances_nifti": "instances.nii.gz", "mask_nifti": "labels.nii.gz"}, {})
    masks = extract_artifacts(result, "biomedparse-v2").masks
    assert masks[0].role == "mask_nifti" and masks[0].is_primary
