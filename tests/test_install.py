"""Install and server tests: the child environment and the server's lifetime."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import textwrap
import threading
import time
import venv
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from MedMLXLib.client import McpHttpClient, MedMLXCancelledError, MedMLXError
from MedMLXLib.install import (
    INSTALL_MARKER,
    Home,
    Installer,
    clean_environment,
    executable_version,
    is_compatible_version,
    latest_version,
    version_key,
)
from MedMLXLib.server import LocalServer, free_port, shared_server, staging_parent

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
        "HOME": str(tmp_path / "home"),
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


def _installer(root: Path) -> Installer:
    return Installer(Home(root), threading.Event())


def test_uninstall_removes_only_what_setup_created(tmp_path: Path) -> None:
    root = tmp_path / "install"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").touch()
    for name in ("uv", "python", "tools", "bin"):
        (root / name).mkdir(parents=True)
        (root / name / "file").touch()
    (root / INSTALL_MARKER).write_text("medmlx-slicer\n", encoding="utf-8")
    (root / "cache").symlink_to(outside)
    (root / "scan.nii.gz").touch()

    _installer(root).uninstall()
    assert [path.name for path in root.iterdir()] == ["scan.nii.gz"]
    assert (outside / "keep.txt").exists()

    (root / "scan.nii.gz").unlink()
    (root / "tools" / "medmlx").mkdir(parents=True)
    _installer(root).uninstall()
    assert not root.exists()
    _installer(root).uninstall()  # nothing left to remove


@pytest.mark.parametrize("other_files", [False, True])
def test_uninstall_and_install_refuse_unmarked_shared_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, other_files: bool
) -> None:
    shared = tmp_path / "shared"
    (shared / "bin").mkdir(parents=True)
    (shared / "bin" / "keep").touch()
    if other_files:
        (shared / "Documents").mkdir()
        (shared / "bin" / "medmlx").touch()
    with pytest.raises(MedMLXError, match="not created by MedMLX setup"):
        _installer(shared).uninstall()
    assert (shared / "bin" / "keep").exists()

    monkeypatch.setattr("MedMLXLib.install.platform_problem", _supported)
    with pytest.raises(MedMLXError, match="contains other files"):
        _installer(shared).install(lambda _s: None, lambda _t, _f: None)


def test_uninstall_refuses_symlink_ancestor(tmp_path: Path) -> None:
    target = tmp_path / "target"
    (target / "sub" / "bin").mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(target)
    with pytest.raises(MedMLXError, match="symlinked"):
        _installer(link / "sub").uninstall()
    assert (target / "sub" / "bin").is_dir()


def test_upgrade_refuses_tampered_uv_and_honors_cancel(tmp_path: Path) -> None:
    root = tmp_path / "install"
    (root / "uv").mkdir(parents=True)
    (root / INSTALL_MARKER).write_text("medmlx-slicer\n", encoding="utf-8")
    uv_bin = root / "uv" / "uv"
    uv_bin.write_text("#!/bin/sh\necho tampered\n", encoding="utf-8")
    uv_bin.chmod(0o755)
    with pytest.raises(MedMLXError, match="security check"):
        _installer(root).upgrade(lambda _t, _f: None)

    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(MedMLXCancelledError):
        Installer(Home(root), cancelled).upgrade(lambda _t, _f: None)


@pytest.mark.skipif(sys.platform != "darwin", reason="cancels the macOS Metal check subprocess")
def test_check_metal_cancels_promptly(tmp_path: Path) -> None:
    root = tmp_path / "install"
    (root / "bin").mkdir(parents=True)
    medmlx = root / "bin" / "medmlx"
    # The shell dies on SIGTERM, but its child keeps the stdout pipe open until SIGKILL.
    medmlx.write_text("#!/bin/sh\n(trap '' TERM; exec sleep 10) & wait\n", encoding="utf-8")
    medmlx.chmod(0o755)
    cancel = threading.Event()
    installer = Installer(Home(root), cancel)
    threading.Timer(0.3, cancel.set).start()
    started = time.monotonic()
    with pytest.raises(MedMLXCancelledError):
        installer.check_metal()
    assert time.monotonic() - started < 5


@pytest.mark.parametrize("cancel", [True, False], ids=["ignore-sigterm", "callback-error"])
def test_upgrade_reaps_child_on_cancel_or_progress_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    installer = _installer(tmp_path)
    uv = installer.home.uv
    uv.parent.mkdir()
    trap = "trap '' TERM" if cancel else ""
    uv.write_text(
        f"#!/bin/sh\n{trap}\necho $$ > child.pid\necho 'Resolved 1 package'\nexec sleep 10\n"
    )
    uv.chmod(0o755)
    monkeypatch.setattr(
        "MedMLXLib.install.UV_BINARY_SHA256", hashlib.sha256(uv.read_bytes()).hexdigest()
    )

    def interrupt(text: str, fraction: float | None) -> None:
        if text.startswith("Resolved"):
            if cancel:
                installer.cancel.set()
                return
            raise RuntimeError("callback error")

    started = time.monotonic()
    try:
        with pytest.raises(
            MedMLXCancelledError if cancel else RuntimeError,
            match="cancelled" if cancel else "callback error",
        ):
            installer.upgrade(interrupt)
        assert time.monotonic() - started < 5
        pid = int((tmp_path / "child.pid").read_text())
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    finally:
        installer.cancel.set()


def test_uninstall_refuses_a_symlinked_folder(tmp_path: Path) -> None:
    target = tmp_path / "target"
    (target / "bin").mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(target)
    with pytest.raises(MedMLXError, match="symlinked"):
        _installer(link).uninstall()
    assert (target / "bin").is_dir()


@contextmanager
def _file_server(body: bytes, *, stall: bool = False) -> Generator[str]:
    """Serve ``body`` at every path; with ``stall``, promise more bytes than are sent."""
    release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(body) + stall))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            if stall:
                release.wait(30)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}/file"
    finally:
        release.set()
        httpd.shutdown()
        httpd.server_close()
        thread.join()


def _supported() -> None:
    """Stands in for ``platform_problem`` so the download also runs on other machines."""


def test_setup_rejects_a_changed_installer_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("MedMLXLib.install.platform_problem", _supported)
    installer = _installer(tmp_path)
    with _file_server(b"not the pinned archive") as url:
        monkeypatch.setattr("MedMLXLib.install.UV_URL", url)
        with pytest.raises(MedMLXError, match="security check"):
            installer.install(lambda _step: None, lambda _text, _fraction: None)
    assert not installer.home.uv.exists()


@pytest.mark.skipif(sys.platform != "darwin", reason="cancels the macOS curl download")
def test_cancel_stops_a_stalled_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("MedMLXLib.install.platform_problem", _supported)
    installer = _installer(tmp_path)

    def cancel_once_started(_text: str, fraction: float | None) -> None:
        if fraction:
            installer.cancel.set()

    with _file_server(b"x" * 100_000, stall=True) as url:
        monkeypatch.setattr("MedMLXLib.install.UV_URL", url)
        started = time.monotonic()
        with pytest.raises(MedMLXCancelledError):
            installer.install(lambda _step: None, cancel_once_started)
        assert time.monotonic() - started < 10


def test_update_check_offers_only_compatible_releases(monkeypatch: pytest.MonkeyPatch) -> None:
    good, yanked = {"yanked": False}, {"yanked": True}
    releases: dict[str, list[dict[str, bool]]] = {
        "0.17.9": [good],
        "0.18.post2": [good],
        "0.18.1": [good],
        "0.18.2": [good],
        "0.18.10": [yanked, good],
        "0.18.11": [yanked],
        "0.18.12": [],
        "0.18.13rc1": [good],
        "0.19": [good],
        "0.19.0": [good],
    }
    assert version_key("0.18.1") > version_key("0.18.post2") > version_key("0.18.0")
    with _file_server(json.dumps({"releases": releases}).encode()) as url:
        monkeypatch.setattr("MedMLXLib.install.PYPI_URL", url)
        assert latest_version() == "0.18.10"
    with _file_server(
        json.dumps({"releases": {"0.18.post2": [good], "0.18.1": [good]}}).encode()
    ) as url:
        monkeypatch.setattr("MedMLXLib.install.PYPI_URL", url)
        assert latest_version() == "0.18.1"
    with _file_server(json.dumps({"releases": {"0.19.0": [good]}}).encode()) as url:
        monkeypatch.setattr("MedMLXLib.install.PYPI_URL", url)
        with pytest.raises(MedMLXError, match="no MedMLX release"):
            latest_version()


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


@pytest.mark.parametrize("during_launch,ready", [(False, False), (True, True), (True, False)])
def test_stop_during_startup_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, during_launch: bool, ready: bool
) -> None:
    server = LocalServer(Home(tmp_path), port=free_port())
    probing, resume = threading.Event(), threading.Event()

    def ping(self: McpHttpClient, timeout: float = 2.0) -> bool:
        if server.owned != during_launch:
            return False
        probing.set()
        assert resume.wait(10)
        return ready

    monkeypatch.setattr(McpHttpClient, "ping", ping)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(server.connect_or_start, _fake_medmlx(tmp_path), threading.Event(), 5)
        try:
            assert probing.wait(5)
            server.stop()
        finally:
            resume.set()
        with pytest.raises(MedMLXCancelledError):
            future.result(timeout=5)
    assert server.log_path.exists() == during_launch


@pytest.mark.skipif(sys.platform != "darwin", reason="starts the server as arm64 with arch")
def test_server_starts_stops_and_is_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTHONHOME", _SLICER_ENV["PYTHONHOME"])
    server = LocalServer(Home(tmp_path), port=free_port())
    server.log_path.parent.mkdir()
    server.log_path.write_text("earlier session")
    server.connect_or_start(_fake_medmlx(tmp_path), threading.Event(), timeout=30)
    assert server.owned and server.alive()
    log = server.log_path.read_text()
    assert "serve --http" in log and "earlier session" not in log

    other = LocalServer(Home(tmp_path), port=server.port)
    other.connect_or_start(None, threading.Event())
    assert not other.owned  # a running server is reused, never started twice
    other.stop()
    assert server.alive()

    server.stop()
    assert not McpHttpClient(server.endpoint).ping(timeout=1.0)


@pytest.mark.skipif(sys.platform != "darwin", reason="starts the server as arm64 with arch")
@pytest.mark.parametrize(
    ("output", "hinted"),
    [
        ("ImportError: MCP is optional; install it with `uv pip install medmlx[mcp]`", True),
        ("ModuleNotFoundError: No module named 'mcp'", True),
        ("PermissionError: medmlx/mcp-http-token fails its mode check", False),
    ],
)
def test_early_exit_explains_a_missing_mcp_extra(tmp_path: Path, output: str, hinted: bool) -> None:
    exe = tmp_path / "medmlx"
    exe.write_text(f"#!/bin/sh\ncat <<'END'\n{output}\nEND\nexit 1\n")
    exe.chmod(0o755)
    server = LocalServer(Home(tmp_path), port=free_port())
    with pytest.raises(MedMLXError) as raised:
        server.connect_or_start(exe, threading.Event(), timeout=30)
    assert output in str(raised.value)
    assert (
        'uv tool install --python 3.13 "medmlx[segment,vision,mcp]"' in str(raised.value)
    ) is hinted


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


def test_executable_version_uses_clean_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTHONHOME", "/slicer")
    command = tmp_path / "medmlx"
    assert executable_version(command) is None
    command.write_text(
        '#!/bin/sh\n[ "$1" = "--version" ] && [ -z "$PYTHONHOME" ] && echo medmlx 0.18.4.post2\n'
    )
    command.chmod(0o755)
    assert executable_version(command, Home(tmp_path / "private")) == "0.18.4.post2"
    command.write_text("#!/bin/sh\necho wrong program 0.18.1\n")
    assert executable_version(command) is None
    assert is_compatible_version("0.18.0")
    assert is_compatible_version("0.18.4.post2")
    assert not is_compatible_version("0.19.0")
    assert not is_compatible_version("not a version")


def test_executable_version_reads_venv_metadata_through_uv_link(tmp_path: Path) -> None:
    env = tmp_path / ".venv"
    venv.EnvBuilder(symlinks=True).create(env)
    lib = env / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    dist = lib / "medmlx-0.18.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Name: medmlx\nVersion: 0.18.0\n")
    command = env / "bin" / "medmlx"
    command.write_text("#!/bin/sh\nexit 2\n")
    command.chmod(0o755)
    link = tmp_path / "medmlx"
    link.symlink_to(command)
    assert executable_version(link) == "0.18.0"


def test_executable_version_private_probe_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = Home(tmp_path)
    for file in (home.tool_python, home.medmlx):
        file.parent.mkdir(parents=True)
        file.touch()

    def timeout(*args: object, **kwargs: object) -> None:
        raise subprocess.TimeoutExpired("python", 30)

    monkeypatch.setattr(subprocess, "run", timeout)
    assert executable_version(home.medmlx, home) is None


def test_shared_server_and_restricted_staging(tmp_path: Path) -> None:
    root = tmp_path / "server"
    root.mkdir()
    default = tmp_path / "outside"
    default.mkdir()
    server = shared_server(Home(root))
    assert shared_server(Home(root)) is server
    assert shared_server(Home(default)) is not server
    assert staging_parent(default, root, False) == default
    assert staging_parent(default, None, True) == default
    assert staging_parent(root / "temp", root, True) == root / "temp"
    link = root / "link"
    link.symlink_to(default)
    staging = staging_parent(link, root, True)
    assert staging == root / ".medmlx-slicer-tmp" and staging.is_dir()
    staging.rmdir()
    staging.symlink_to(default)
    with pytest.raises(MedMLXError, match="symbolic link"):
        staging_parent(default, root, True)
    default.rmdir()
    with pytest.raises(MedMLXError, match="symbolic link"):
        staging_parent(default, root, True)
    staging.unlink()
    staging.touch()
    with pytest.raises(MedMLXError, match="not a directory"):
        staging_parent(default, root, True)
