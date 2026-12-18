"""Private MedMLX install for Slicer: uv, Python 3.13 and ``medmlx`` in one folder.

Everything lives under :func:`default_home` (``~/Library/Application Support/MedMLX/Slicer``):
a pinned ``uv`` binary, a uv-managed Python, the ``medmlx`` tool environment and uv's cache.
Nothing is installed into Slicer's Python, the user's shell or ``~/.local``, so removing that
folder removes the install. Model weights stay in the Hugging Face cache that every MedMLX
install shares.

Standard library only; call from a worker thread. Nothing here touches Slicer or Qt.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import urllib.request
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO, cast

from MedMLXLib.client import MedMLXCancelledError, MedMLXError

UV_VERSION = "0.13.7"
UV_URL = (
    f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/uv-aarch64-apple-darwin.tar.gz"
)
PYTHON_VERSION = "3.13"
PACKAGE = "medmlx"
PACKAGE_SPEC = "medmlx[segment,mcp]"
PYPI_URL = "https://pypi.org/pypi/medmlx/json"
MIN_MACOS = (14, 0)

# Environment kept for uv and medmlx. Slicer sets PYTHONHOME, PYTHONPATH, DYLD_LIBRARY_PATH,
# QT_PLUGIN_PATH and SSL_CERT_FILE for its own Python 3.12; inherited by a Python 3.13
# process they make it load Slicer's standard library and fail at startup.
_KEEP = frozenset(
    {
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "TMPDIR",
        "LANG",
        "TERM",
        "XDG_CONFIG_HOME",  # where medmlx keeps its HTTP token; the client reads the same file
        "__CF_USER_TEXT_ENCODING",
    }
)
_KEEP_PREFIXES = ("LC_", "HF_", "HUGGING_FACE_", "MEDMLX_")
_PROXY = frozenset({"http_proxy", "https_proxy", "no_proxy", "all_proxy"})
_SYSTEM_PATH = "/usr/bin:/bin:/usr/sbin:/sbin"

Progress = Callable[[str, "float | None"], None]
"""Status line and step fraction in ``[0, 1]`` (``None`` while the length is unknown)."""


@dataclass(frozen=True)
class Home:
    """Folders of the private install."""

    root: Path

    @property
    def uv(self) -> Path:
        return self.root / "uv" / "uv"

    @property
    def bin(self) -> Path:
        return self.root / "bin"

    @property
    def medmlx(self) -> Path:
        return self.bin / "medmlx"

    @property
    def tool_python(self) -> Path:
        return self.root / "tools" / PACKAGE / "bin" / "python"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    def uv_environment(self) -> dict[str, str]:
        """Variables that keep every uv folder inside the install."""
        return {
            "UV_TOOL_DIR": str(self.root / "tools"),
            "UV_TOOL_BIN_DIR": str(self.bin),
            "UV_PYTHON_INSTALL_DIR": str(self.root / "python"),
            "UV_PYTHON_BIN_DIR": str(self.root / "python" / "bin"),
            "UV_CACHE_DIR": str(self.root / "cache"),
            "UV_PYTHON_PREFERENCE": "only-managed",
            "UV_NO_CONFIG": "1",
            "UV_NATIVE_TLS": "1",  # trust the macOS keychain, as hospital proxies require
            "UV_NO_PROGRESS": "1",
        }


def default_home() -> Home:
    """``$MEDMLX_SLICER_HOME`` or ``~/Library/Application Support/MedMLX/Slicer``."""
    override = os.environ.get("MEDMLX_SLICER_HOME", "").strip()
    if override:
        return Home(Path(override).expanduser())
    return Home(Path.home() / "Library" / "Application Support" / "MedMLX" / "Slicer")


def clean_environment(
    source: Mapping[str, str], home: Home | None = None, *, uv: bool = False
) -> dict[str, str]:
    """A child environment free of Slicer's Python, Qt and loader variables.

    Keeps the user's identity, locale, Hugging Face, MedMLX and proxy settings. ``PATH`` is
    the install's ``bin`` folder plus the system folders; ``uv`` adds the install's uv folders.
    """
    env = {
        key: value
        for key, value in source.items()
        if key in _KEEP or key.startswith(_KEEP_PREFIXES) or key.lower() in _PROXY
    }
    env["PATH"] = f"{home.bin}:{_SYSTEM_PATH}" if home else _SYSTEM_PATH
    env["PYTHONUNBUFFERED"] = "1"
    if uv and home:
        env.update(home.uv_environment())
    return env


def native_command(command: list[str]) -> list[str]:
    """Run ``command`` as arm64 even when Slicer itself runs under Rosetta.

    The stable Slicer for macOS is an Intel build; its children would otherwise prefer the
    x86_64 slice of universal binaries, and MLX needs a native process.
    """
    if sys.platform == "darwin":
        return ["/usr/bin/arch", "-arm64", *command]
    return command


def _sysctl(name: str) -> str:
    try:
        return subprocess.run(
            ["/usr/sbin/sysctl", "-n", name], capture_output=True, text=True, check=False
        ).stdout.strip()
    except OSError:
        return ""


def platform_problem() -> str | None:
    """Why this Mac cannot run MedMLX, or ``None`` if it can."""
    if sys.platform != "darwin":
        return "MedMLX runs on Macs with Apple silicon."
    # hw.optional.arm64 is 1 on Apple silicon, also inside a Rosetta process.
    if _sysctl("hw.optional.arm64") != "1":
        return "MedMLX needs a Mac with Apple silicon (M1 or later)."
    release = platform.mac_ver()[0]
    try:
        version = tuple(int(part) for part in release.split(".")[:2])
    except ValueError:
        return None
    if version < MIN_MACOS:
        return f"MedMLX needs macOS 14 or later; this Mac runs macOS {release}."
    return None


def memory_bytes() -> int:
    """Physical memory of this Mac in bytes (0 if unknown)."""
    value = _sysctl("hw.memsize")
    return int(value) if value.isdigit() else 0


def free_disk_bytes(path: Path) -> int:
    """Free space on the volume that will hold ``path``."""
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free


def find_medmlx(home: Home) -> Path | None:
    """The ``medmlx`` command to use: the private install, then the user's own.

    Slicer started from the Finder has a minimal ``PATH``, so uv's default tool folder
    ``~/.local/bin`` is checked by name.
    """
    candidates = [home.medmlx, Path.home() / ".local" / "bin" / "medmlx"]
    on_path = shutil.which("medmlx")
    if on_path:
        candidates.append(Path(on_path))
    return next((path for path in candidates if os.access(path, os.X_OK)), None)


def installed_version(home: Home) -> str | None:
    """Version of ``medmlx`` in the private install, or ``None`` if it is not installed."""
    if not (home.medmlx.exists() and home.tool_python.exists()):
        return None
    result = subprocess.run(
        native_command(
            [
                str(home.tool_python),
                "-c",
                "import importlib.metadata as m; print(m.version('medmlx'))",
            ]
        ),
        capture_output=True,
        text=True,
        env=clean_environment(os.environ, home),
        check=False,
    )
    return result.stdout.strip() or None if result.returncode == 0 else None


def latest_version(timeout: float = 10.0) -> str:
    """Newest ``medmlx`` release on PyPI."""
    opener = urllib.request.build_opener()
    try:
        with opener.open(PYPI_URL, timeout=timeout) as response:
            payload: object = json.loads(response.read().decode("utf-8"))
    except OSError as error:
        raise MedMLXError(f"Could not reach PyPI to check for updates: {error}") from error
    info = cast("dict[str, object]", payload).get("info") if isinstance(payload, dict) else None
    version = cast("dict[str, object]", info).get("version") if isinstance(info, dict) else None
    if not isinstance(version, str):
        raise MedMLXError("PyPI returned no medmlx version")
    return version


def version_key(version: str) -> tuple[int, ...]:
    """Numeric release tuple for comparing plain ``X.Y.Z`` versions."""
    parts: list[int] = []
    for part in version.split("."):
        digits = "".join(c for c in part if c.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


@dataclass(frozen=True)
class Step:
    """One stage of the install, shown as a checklist row."""

    key: str
    title: str


INSTALL_STEPS = (
    Step("uv", "Download the installer"),
    Step("python", f"Install Python {PYTHON_VERSION}"),
    Step("medmlx", "Install MedMLX"),
    Step("check", "Check Metal"),
)


class Installer:
    """Install, update or remove the private MedMLX; one operation at a time."""

    def __init__(self, home: Home, cancel: threading.Event) -> None:
        self.home = home
        self.cancel = cancel
        self._log: IO[str] | None = None

    # -- public operations ---------------------------------------------------------------

    def install(self, on_step: Callable[[int], None], progress: Progress) -> str:
        """Run every step in :data:`INSTALL_STEPS`; return the installed ``medmlx`` version."""
        problem = platform_problem()
        if problem:
            raise MedMLXError(problem)
        self.home.root.mkdir(parents=True, exist_ok=True)
        with self._logging("install"):
            on_step(0)
            self._ensure_uv(progress)
            on_step(1)
            progress(f"Installing Python {PYTHON_VERSION}", None)
            self._run([str(self.home.uv), "python", "install", PYTHON_VERSION], progress)
            on_step(2)
            progress("Downloading MedMLX and its models' runtimes", None)
            self._run(
                [
                    str(self.home.uv),
                    "tool",
                    "install",
                    "--force",
                    "--python",
                    PYTHON_VERSION,
                    PACKAGE_SPEC,
                ],
                progress,
            )
            on_step(3)
            progress("Checking Metal", None)
            self.check_metal()
        version = installed_version(self.home)
        if version is None:
            raise MedMLXError(f"MedMLX did not install; see {self.log_path('install')}")
        return version

    def upgrade(self, progress: Progress) -> str:
        """Upgrade ``medmlx`` and its runtimes in place; return the new version."""
        if not self.home.uv.exists():
            raise MedMLXError(
                "MedMLX was not installed by Slicer; update it where you installed it."
            )
        with self._logging("update"):
            progress("Updating MedMLX", None)
            self._run([str(self.home.uv), "tool", "upgrade", PACKAGE], progress)
        version = installed_version(self.home)
        if version is None:
            raise MedMLXError(f"The update failed; see {self.log_path('update')}")
        return version

    def check_metal(self) -> None:
        """Ask ``medmlx runtime`` whether MLX reaches the GPU."""
        result = subprocess.run(
            native_command([str(self.home.medmlx), "runtime"]),
            capture_output=True,
            text=True,
            env=clean_environment(os.environ, self.home),
            check=False,
            timeout=300,
        )
        self._write(result.stdout + result.stderr)
        try:
            probe: object = json.loads(result.stdout)
        except ValueError:
            probe = None
        mlx = cast("dict[str, object]", probe).get("mlx") if isinstance(probe, dict) else None
        if not (isinstance(mlx, dict) and cast("dict[str, object]", mlx).get("usable") is True):
            last = (result.stderr.strip().splitlines() or ["MLX reported no usable Metal device"])[
                -1
            ]
            raise MedMLXError(f"MedMLX installed but cannot use the GPU.\n{last}")

    def uninstall(self) -> None:
        """Delete the private install. Cached model weights are kept."""
        if self.home.root.exists():
            shutil.rmtree(self.home.root)

    def log_path(self, name: str) -> Path:
        return self.home.logs / f"{name}.log"

    # -- steps --------------------------------------------------------------------------

    def _ensure_uv(self, progress: Progress) -> None:
        if self._uv_version() == UV_VERSION:
            progress("Installer ready", 1.0)
            return
        target = self.home.uv.parent
        target.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.home.root) as scratch:
            archive = Path(scratch) / "uv.tar.gz"
            self._download(UV_URL, archive, progress)
            with tarfile.open(archive) as tar:
                member = next(
                    (m for m in tar.getmembers() if m.isfile() and Path(m.name).name == "uv"),
                    None,
                )
                if member is None:
                    raise MedMLXError("The uv download did not contain the uv program")
                source = tar.extractfile(member)
                if source is None:
                    raise MedMLXError("The uv download could not be read")
                staged = Path(scratch) / "uv"
                with source, staged.open("wb") as out:
                    shutil.copyfileobj(source, out)
            staged.chmod(0o755)
            os.replace(staged, self.home.uv)
        if self._uv_version() != UV_VERSION:
            raise MedMLXError(f"The downloaded installer does not run; see {self._log_name()}")

    def _uv_version(self) -> str | None:
        if not self.home.uv.exists():
            return None
        result = subprocess.run(
            native_command([str(self.home.uv), "--version"]),
            capture_output=True,
            text=True,
            env=clean_environment(os.environ, self.home, uv=True),
            check=False,
        )
        words = result.stdout.split()
        return words[1] if result.returncode == 0 and len(words) > 1 else None

    def _download(self, url: str, path: Path, progress: Progress) -> None:
        self._write(f"GET {url}\n")
        try:
            with urllib.request.urlopen(url, timeout=60) as response, path.open("wb") as out:
                total = int(response.headers.get("Content-Length") or 0)
                done = 0
                while chunk := response.read(1 << 16):
                    if self.cancel.is_set():
                        raise MedMLXCancelledError("Setup was cancelled")
                    out.write(chunk)
                    done += len(chunk)
                    progress(
                        f"Downloading the installer ({done / 1e6:.0f} of {total / 1e6:.0f} MB)"
                        if total
                        else "Downloading the installer",
                        done / total if total else None,
                    )
        except OSError as error:
            raise MedMLXError(
                f"Could not download the installer. Check the internet connection.\n{error}"
            ) from error

    def _run(self, command: list[str], progress: Progress) -> None:
        """Run a uv command, streaming its lines to the log and the status line."""
        self._write(f"$ {' '.join(command)}\n")
        proc = subprocess.Popen(
            native_command(command),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=clean_environment(os.environ, self.home, uv=True),
            cwd=self.home.root,
        )
        lines: list[str] = []
        stop = threading.Event()

        def watch_cancel() -> None:
            while not stop.wait(0.2):
                if self.cancel.is_set() and proc.poll() is None:
                    proc.terminate()

        watcher = threading.Thread(target=watch_cancel, daemon=True)
        watcher.start()
        for line in cast("IO[str]", proc.stdout):
            self._write(line)
            lines.append(line.rstrip())
            text = _uv_status(line)
            if text:
                progress(text, None)
        proc.wait()
        stop.set()
        watcher.join()
        if self.cancel.is_set():
            raise MedMLXCancelledError("Setup was cancelled")
        if proc.returncode != 0:
            detail = "\n".join(line for line in lines[-12:] if line)
            raise MedMLXError(
                f"{command[1]} {command[2]} failed (exit {proc.returncode}).\n{detail}"
            )

    # -- logging --------------------------------------------------------------------------

    @contextmanager
    def _logging(self, name: str) -> Generator[None, None, None]:
        path = self.log_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as log:
            self._log = log
            try:
                yield
            finally:
                self._log = None

    def _log_name(self) -> str:
        return str(self._log.name) if self._log else str(self.home.logs)

    def _write(self, text: str) -> None:
        if self._log:
            self._log.write(text)
            self._log.flush()


def _uv_status(line: str) -> str:
    """The uv summary lines worth showing ("Resolved 120 packages in 1.2s", ...), else empty."""
    text = line.strip()
    return text if text.startswith(("Resolved", "Prepared", "Installed", "Downloading")) else ""
