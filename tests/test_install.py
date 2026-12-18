"""Install and server tests: the child environment and the server's lifetime."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from MedMLXLib.client import McpHttpClient
from MedMLXLib.install import Home, clean_environment
from MedMLXLib.server import LocalServer, free_port

# Variables 3D Slicer 5.13 sets in its own process, observed with os.environ.
_SLICER_ENV = {
    "PYTHONHOME": "/Applications/Slicer.app/Contents/lib/Python",
    "PYTHONPATH": "/Applications/Slicer.app/Contents/lib/Python/lib/python3.12",
    "PYTHONNOUSERSITE": "1",
    "DYLD_LIBRARY_PATH": "/Applications/Slicer.app/Contents/lib",
    "QT_PLUGIN_PATH": "/Applications/Slicer.app/Contents/lib/QtPlugins",
    "SSL_CERT_FILE": "/Applications/Slicer.app/Contents/share/cacert.pem",
    "SLICER_HOME": "/Applications/Slicer.app/Contents",
    "PATH": "/Applications/Slicer.app/Contents/bin:/usr/bin",
}


def test_child_environment_drops_slicer_python_and_keeps_user_settings(tmp_path: Path) -> None:
    """A Python 3.13 child that inherits Slicer's PYTHONHOME loads Slicer's 3.12 stdlib."""
    home = Home(tmp_path)
    source = {
        **_SLICER_ENV,
        "HOME": "/Users/u",
        "HF_TOKEN": "hf_x",
        "https_proxy": "http://proxy:3128",
        "NO_PROXY": "localhost",
        "LC_ALL": "en_US.UTF-8",
    }
    env = clean_environment(source, home, uv=True)
    for key in _SLICER_ENV.keys() - {"PATH"}:
        assert key not in env
    assert env["PATH"] == f"{home.bin}:/usr/bin:/bin:/usr/sbin:/sbin"
    assert env["HF_TOKEN"] == "hf_x"
    assert env["https_proxy"] == "http://proxy:3128"
    assert env["NO_PROXY"] == "localhost"
    assert env["UV_TOOL_DIR"] == str(tmp_path / "tools")
    assert env["UV_PYTHON_PREFERENCE"] == "only-managed"


_FAKE_SERVER = """\
#!{python}
# Minimal stand-in for `medmlx serve --http --port PORT`: answers MCP tools/list.
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

assert "PYTHONHOME" not in os.environ
port = int(sys.argv[sys.argv.index("--port") + 1])

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        tools = [{{"name": n}} for n in ("run_model", "get_job", "describe_model")]
        body = json.dumps({{"jsonrpc": "2.0", "id": request["id"], "result": {{"tools": tools}}}})
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body.encode())

HTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""


def _fake_medmlx(directory: Path) -> Path:
    exe = directory / "medmlx"
    exe.write_text(_FAKE_SERVER.format(python=sys.executable))
    exe.chmod(0o755)
    return exe


@pytest.mark.skipif(sys.platform != "darwin", reason="starts the server as arm64 with arch")
def test_server_starts_stops_and_is_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTHONHOME", _SLICER_ENV["PYTHONHOME"])
    server = LocalServer(Home(tmp_path), port=free_port())
    server.connect_or_start(_fake_medmlx(tmp_path), threading.Event(), timeout=30)
    assert server.owned and server.alive()

    other = LocalServer(Home(tmp_path), port=server.port)
    other.connect_or_start(None, threading.Event())
    assert not other.owned  # a running server is reused, never started twice
    other.stop()
    assert server.alive()

    server.stop()
    assert not McpHttpClient(server.endpoint).ping(timeout=1.0)


@pytest.mark.skipif(sys.platform != "darwin", reason="starts the server as arm64 with arch")
def test_server_stops_when_slicer_exits(tmp_path: Path) -> None:
    """The watchdog stops the server when its parent dies without calling stop()."""
    port = free_port()
    exe = _fake_medmlx(tmp_path)
    parent = textwrap.dedent(
        f"""
        import os, threading
        from pathlib import Path
        from MedMLXLib.install import Home
        from MedMLXLib.server import LocalServer
        server = LocalServer(Home(Path({str(tmp_path)!r})), port={port})
        server.connect_or_start(Path({str(exe)!r}), threading.Event(), timeout=30)
        os._exit(0)  # like a crash: no cleanup runs
        """
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).parents[1] / "MedMLX")}
    subprocess.run([sys.executable, "-c", parent], env=env, check=True, timeout=60)
    client = McpHttpClient(f"127.0.0.1:{port}")
    deadline = time.monotonic() + 10
    while client.ping(timeout=0.5) and time.monotonic() < deadline:
        time.sleep(0.25)
    assert not client.ping(timeout=0.5)
