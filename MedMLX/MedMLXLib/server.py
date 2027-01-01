"""Start, reuse and stop the local ``medmlx serve --http`` that the Slicer module talks to.

A server already answering on the port (one the user started, or one left by an earlier
Slicer session) is reused and never stopped. A server this module starts runs under a
small shell watchdog that stops it when Slicer exits, crashes included, so no orphaned
process keeps memory after Slicer is gone.

Standard library only; call from a worker thread.
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path

from MedMLXLib.client import McpHttpClient, MedMLXCancelledError, MedMLXError
from MedMLXLib.install import Home, clean_environment, native_command

DEFAULT_PORT = 8766

# What a medmlx installed without its mcp extra prints before it exits.
_MISSING_MCP = ("medmlx[mcp]", "No module named 'mcp", "metadata was found for mcp")
_MCP_HINT = (
    "Install MedMLX with the segment, vision and mcp extras: "
    'uv tool install --python 3.13 "medmlx[segment,vision,mcp]"'
)

# Runs "$@" (the server) and stops it when the parent PID or the server goes away.
# `sleep & wait` keeps the TERM trap responsive while waiting.
_WATCHDOG = """
"$@" &
child=$!
trap 'kill -TERM "$child" 2>/dev/null; wait "$child"; exit 0' TERM INT HUP
while kill -0 "$MEDMLX_PARENT_PID" 2>/dev/null && kill -0 "$child" 2>/dev/null; do
  sleep 1 & wait $!
done
kill -TERM "$child" 2>/dev/null
wait "$child"
"""


def endpoint_for(port: int) -> str:
    return f"http://127.0.0.1:{port}/mcp"


def port_is_free(port: int) -> bool:
    """Whether nothing listens on the loopback ``port``."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class LocalServer:
    """One MedMLX server: found on the port, or started here and owned by this process."""

    def __init__(self, home: Home, port: int = DEFAULT_PORT) -> None:
        self.home = home
        self.port = port
        self.owned = False
        self.executable: Path | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()
        self._proc_lock = threading.Lock()
        self._stop_requested = threading.Event()

    @property
    def endpoint(self) -> str:
        return endpoint_for(self.port)

    @property
    def log_path(self) -> Path:
        return self.home.logs / "server.log"

    def alive(self) -> bool:
        """Whether the server answers now."""
        with self._proc_lock:
            proc = self._proc
        if proc is not None and proc.poll() is not None:
            return False
        return McpHttpClient(self.endpoint).ping()

    def connect_or_start(
        self, executable: Path | None, cancel: threading.Event, timeout: float = 120.0
    ) -> None:
        """Reuse a server on the preferred port, or start ``executable serve --http``."""
        with self._lock:
            with self._proc_lock:
                proc = self._proc
                # Reset before the first probe so _start cannot lose a stop
                # request received while checking the port.
                self._stop_requested.clear()
            ready = McpHttpClient(self.endpoint).ping()
            if cancel.is_set() or self._stop_requested.is_set():
                raise MedMLXCancelledError("Cancelled")
            if ready:
                self.owned = proc is not None and proc.poll() is None
                return
            if executable is None:
                raise MedMLXError("MedMLX is not installed.")
            if not port_is_free(self.port):
                self.port = free_port()
            self._start(executable, cancel, timeout)

    def _start(self, executable: Path, cancel: threading.Event, timeout: float) -> None:
        self.home.logs.mkdir(parents=True, exist_ok=True)
        command = native_command(
            [
                str(executable),
                "serve",
                "--http",
                "--port",
                str(self.port),
                "--root",
                str(Path.home()),
            ]
        )
        env = clean_environment(os.environ, self.home)
        env["MEDMLX_PARENT_PID"] = str(os.getpid())
        with self.log_path.open("wb") as log:  # keep one session, so the log cannot grow forever
            log.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(command)}\n".encode())
            proc = subprocess.Popen(
                ["/bin/sh", "-c", _WATCHDOG, "medmlx-watchdog", *command],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=self.home.root if self.home.root.is_dir() else Path.home(),
                start_new_session=True,  # own process group, so stop() reaches every child
            )
        with self._proc_lock:
            self._proc = proc
            self.owned = True
            self.executable = executable
        deadline = time.monotonic() + timeout
        client = McpHttpClient(self.endpoint)
        while True:
            ready = client.ping(timeout=1.0)
            if cancel.is_set() or self._stop_requested.is_set():
                self.stop()
                raise MedMLXCancelledError("Cancelled")
            if ready:
                return
            if proc.poll() is not None:
                with self._proc_lock:
                    if self._proc is not proc:
                        raise MedMLXCancelledError("Cancelled")
                    self._proc = None
                tail = self.log_tail()
                message = f"The MedMLX server stopped while starting.\n{tail}"
                if any(text in tail for text in _MISSING_MCP):
                    message += f"\n{_MCP_HINT}"
                raise MedMLXError(message)
            if time.monotonic() > deadline:
                self.stop()
                raise MedMLXError("The MedMLX server did not start in time.\n" + self.log_tail())
            self._stop_requested.wait(0.5)

    def stop(self) -> None:
        """Stop the server if this process started it; a reused server is left running."""
        with self._proc_lock:
            self._stop_requested.set()
            proc, self._proc = self._proc, None
        if proc is None or proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        except ProcessLookupError:
            pass

    def log_tail(self, lines: int = 15) -> str:
        try:
            text = self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return "\n".join(text.strip().splitlines()[-lines:])


_servers: dict[Home, LocalServer] = {}
_servers_lock = threading.Lock()


def shared_server(home: Home) -> LocalServer:
    """Share launch ownership and the selected port across Slicer modules."""
    with _servers_lock:
        if home not in _servers:
            _servers[home] = LocalServer(home)
        return _servers[home]


def staging_parent(default_temp: Path, server_root: Path | None, restrict_paths: bool) -> Path:
    """Keep temporary exports under a restricted server's root."""
    if not restrict_paths or server_root is None:
        return default_temp
    if default_temp.resolve().is_relative_to(server_root.resolve()):
        return default_temp
    staging = server_root / ".medmlx-slicer-tmp"
    if staging.is_symlink():
        raise MedMLXError(f"Refusing a symbolic link for staging: {staging}")
    if staging.exists() and not staging.is_dir():
        raise MedMLXError(f"The staging path is not a directory: {staging}")
    staging.mkdir(mode=0o700, exist_ok=True)
    return staging
