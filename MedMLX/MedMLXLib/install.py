"""Private MedMLX install for Slicer: uv, Python 3.13 and ``medmlx`` in one folder.

Everything lives under :func:`default_home` (``~/Library/Application Support/MedMLX/Slicer``):
a pinned ``uv`` binary, a uv-managed Python, the ``medmlx`` tool environment and uv's cache.
Nothing is installed into Slicer's Python, the user's shell or ``~/.local``, so removing that
folder removes the install. Model weights stay in the Hugging Face cache that every MedMLX
install shares.

Standard library only; call from a worker thread. Nothing here touches Slicer or Qt.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import IO, cast

from MedMLXLib.client import MedMLXCancelledError, MedMLXError

UV_VERSION = "0.13.7"
UV_URL = (
    f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/uv-aarch64-apple-darwin.tar.gz"
)
# Digest of that archive, published next to it as uv-aarch64-apple-darwin.tar.gz.sha256.
UV_SHA256 = "81b811b57e4624df7ed3aac148e0359100d9962f3d9dce00aec533dc2e086731"
# Digest of the uv executable extracted from that archive.
UV_BINARY_SHA256 = "0f333833a6d011710d3edc0e45b55d3d934aef15bb83a25b29848c241ac513b4"
PYTHON_VERSION = "3.13"
PACKAGE = "medmlx"
# Releases this module works with. Change the three together.
PACKAGE_SPEC = "medmlx[segment,vision,mcp]>=0.18,<0.19"
MIN_COMPATIBLE_VERSION = (0, 18, 0)
MAX_COMPATIBLE_VERSION = (0, 19, 0)  # excluded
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
# Everything setup creates in the install folder, and all that uninstall removes.
_MANAGED_ENTRIES = ("uv", "python", "tools", "bin", "cache", "logs")
INSTALL_MARKER = ".medmlx-slicer-install"
_SYSTEM_SYMLINKS = frozenset({"/tmp", "/var", "/etc"})
# Slicer's Python trusts only its bundled certificates. macOS's curl also trusts the keychain,
# where hospitals install their proxy's certificate. -q ignores the user's ~/.curlrc.
_CURL = (
    "/usr/bin/curl",
    "-q",
    "--fail",
    "--silent",
    "--show-error",
    "--location",
    "--proto-redir",
    "=https",
)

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
            "UV_SYSTEM_CERTS": "1",  # trust the macOS keychain, as hospital proxies require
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
            ["/usr/sbin/sysctl", "-n", name],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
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
    try:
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
            timeout=30,
        )
    except subprocess.TimeoutExpired as error:
        raise MedMLXError("MedMLX did not report its version within 30 seconds.") from error
    return result.stdout.strip() or None if result.returncode == 0 else None


def executable_version(executable: Path, home: Home | None = None) -> str | None:
    """Probe the selected command, including uv tool links to a private environment."""
    try:
        if home is not None and executable == home.medmlx and home.tool_python.is_file():
            return installed_version(home)
        if not executable.is_file() or not os.access(executable, os.X_OK):
            return None
        command = executable.resolve(strict=True)
        # The 0.18 CLI has no --version. Its console script and Python share a
        # virtual environment. Isolated mode excludes user packages and the cwd.
        python = command.with_name("python")
        if python.is_file() and (command.parent.parent / "pyvenv.cfg").is_file():
            args = [
                str(python),
                "-I",
                "-c",
                "import importlib.metadata as m; print(m.version('medmlx'))",
            ]
        else:
            args = [str(command), "--version"]
        result = subprocess.run(
            native_command(args),
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            env=clean_environment(os.environ, home),
            check=False,
            timeout=15,
        )
    except (MedMLXError, OSError, subprocess.TimeoutExpired, UnicodeError):
        return None
    match = re.fullmatch(
        r"(?:medmlx\s+)?(\d+(?:\.\d+)+(?:\.post\d+)?)", result.stdout.strip(), re.IGNORECASE
    )
    return match[1] if result.returncode == 0 and match else None


def is_compatible_version(version: str) -> bool:
    return MIN_COMPATIBLE_VERSION <= version_key(version)[0] < MAX_COMPATIBLE_VERSION


def _read_url(url: str, timeout: float) -> str:
    if sys.platform == "darwin":
        result = subprocess.run(
            [*_CURL, "--max-time", str(timeout), url],
            capture_output=True,
            encoding="utf-8",
            env=clean_environment(os.environ),
            check=False,
            timeout=timeout + 5,
        )
        if result.returncode:
            raise OSError(result.stderr.strip() or f"curl failed (exit {result.returncode})")
        return result.stdout
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read().decode("utf-8")


def latest_version(timeout: float = 10.0) -> str:
    """Newest ``medmlx`` release on PyPI that :data:`PACKAGE_SPEC` allows.

    Skips prereleases and yanked releases, which uv would not install.
    """
    try:
        payload: object = json.loads(_read_url(PYPI_URL, timeout))
    except (OSError, subprocess.TimeoutExpired) as error:
        raise MedMLXError(f"Could not reach PyPI to check for updates.\n{error}") from error
    except ValueError as error:
        raise MedMLXError("PyPI sent a reply that could not be read.") from error
    fields = cast("dict[str, object]", payload) if isinstance(payload, dict) else {}
    found = fields.get("releases")
    releases = cast("dict[str, object]", found) if isinstance(found, dict) else {}
    compatible = [
        version
        for version, files in releases.items()
        if re.fullmatch(r"\d+(\.\d+)*(\.post\d+)?", version)
        and is_compatible_version(version)
        and isinstance(files, list)
        and any(
            cast("dict[str, object]", file).get("yanked") is not True
            for file in cast("list[object]", files)
            if isinstance(file, dict)
        )
    ]
    if not compatible:
        raise MedMLXError("PyPI lists no MedMLX release that works with this module.")
    return max(compatible, key=version_key)


def version_key(version: str) -> tuple[tuple[int, int, int], int]:
    """Sortable ``((major, minor, micro), post)`` key for plain ``X.Y.Z[.postN]`` versions."""
    match = re.fullmatch(r"(\d+(?:\.\d+)*)(?:\.post(\d+))?", version.strip())
    if not match:
        return ((0, 0, 0), -1)
    nums = [int(part) for part in match.group(1).split(".")[:3]]
    while len(nums) < 3:
        nums.append(0)
    post = int(match.group(2)) if match.group(2) is not None else -1
    return ((nums[0], nums[1], nums[2]), post)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 16):
            digest.update(chunk)
    return digest.hexdigest()


def _terminate_process(proc: subprocess.Popen[str]) -> None:
    if proc.returncode is not None:
        return
    with suppress(ProcessLookupError):
        if sys.platform == "darwin":
            os.killpg(proc.pid, signal.SIGTERM)
            # A grandchild can keep the output pipe open after the leader
            # exits. Reap the leader and wait for the whole session's group.
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                proc.poll()
                os.killpg(proc.pid, 0)
                time.sleep(0.05)
            os.killpg(proc.pid, signal.SIGKILL)
            return
        proc.terminate()
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()


def _has_user_symlink(path: Path) -> bool:
    """Whether ``path`` or an ancestor outside macOS system symlinks is a symlink."""
    current = path
    while True:
        if str(current) not in _SYSTEM_SYMLINKS and current.is_symlink():
            return True
        if current.parent == current:
            return False
        current = current.parent


@dataclass(frozen=True)
class Step:
    """One stage of the install, shown as a checklist row."""

    key: str
    title: str


INSTALL_STEPS = (
    Step("uv", "Download the installer"),
    Step("python", f"Install Python {PYTHON_VERSION}"),
    Step("medmlx", "Install MedMLX"),
    Step("check", "Check the GPU"),
)


class Installer:
    """Install, update or remove the private MedMLX; one operation at a time."""

    def __init__(self, home: Home, cancel: threading.Event) -> None:
        self.home = home
        self.cancel = cancel
        self._log: IO[str] | None = None

    # -- public operations ---------------------------------------------------------------

    def _assert_managed_root(self, *, for_install: bool) -> None:
        root = self.home.root
        if _has_user_symlink(root):
            raise MedMLXError("Refusing to use a symlinked MedMLX install folder.")
        if not root.exists():
            return
        if not root.is_dir():
            raise MedMLXError("The MedMLX install path is not a folder.")
        marker = root / INSTALL_MARKER
        if marker.is_symlink():
            raise MedMLXError("Refusing to use a symlinked MedMLX install marker.")
        if marker.is_file():
            return
        entries = {entry.name for entry in root.iterdir()}
        if not entries or (
            entries <= set(_MANAGED_ENTRIES)
            and (
                (root / "tools" / PACKAGE).is_dir()
                or self.home.medmlx.is_file()
                or self.home.uv.is_file()
            )
        ):
            return
        if for_install:
            raise MedMLXError(
                "The MedMLX install folder contains other files. "
                "Choose an empty folder for MEDMLX_SLICER_HOME."
            )
        raise MedMLXError(
            "Refusing to uninstall from a folder that was not created by MedMLX setup."
        )

    def _uv_is_verified(self) -> bool:
        uv = self.home.uv
        if uv.is_symlink() or not uv.is_file():
            return False
        try:
            return _sha256_file(uv) == UV_BINARY_SHA256
        except OSError:
            return False

    def install(self, on_step: Callable[[int], None], progress: Progress) -> str:
        """Run every step in :data:`INSTALL_STEPS`; return the installed ``medmlx`` version."""
        if self.cancel.is_set():
            raise MedMLXCancelledError("Setup was cancelled")
        problem = platform_problem()
        if problem:
            raise MedMLXError(problem)
        self._assert_managed_root(for_install=True)
        self.home.root.mkdir(parents=True, exist_ok=True)
        marker = self.home.root / INSTALL_MARKER
        if not marker.exists():
            marker.write_text("medmlx-slicer\n", encoding="utf-8")
        with self._logging("install"):
            on_step(0)
            self._ensure_uv(progress)
            on_step(1)
            progress(f"Installing Python {PYTHON_VERSION}", None)
            self._run([str(self.home.uv), "python", "install", PYTHON_VERSION], progress)
            on_step(2)
            progress("Downloading packages", None)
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
            progress("Checking the GPU", None)
            self.check_metal()
        version = installed_version(self.home)
        if version is None:
            raise MedMLXError(f"MedMLX did not install; see {self.log_path('install')}")
        return version

    def upgrade(self, progress: Progress) -> str:
        """Upgrade ``medmlx`` and its runtimes in place; return the new version.

        ``uv tool upgrade`` would keep the requirement recorded at install time, and older
        installs recorded no version limit. Installing the current one replaces it.
        """
        if self.cancel.is_set():
            raise MedMLXCancelledError("Update was cancelled")
        if not self.home.uv.exists():
            raise MedMLXError(
                "MedMLX was not installed by Slicer; update it where you installed it."
            )
        self._assert_managed_root(for_install=True)
        if not self._uv_is_verified():
            raise MedMLXError(
                "The MedMLX installer failed its security check and was not run. "
                "Reinstall MedMLX to replace it."
            )
        with self._logging("update"):
            progress("Updating MedMLX", None)
            self._run(
                [
                    str(self.home.uv),
                    "tool",
                    "install",
                    "--upgrade",
                    "--python",
                    PYTHON_VERSION,
                    PACKAGE_SPEC,
                ],
                progress,
            )
        version = installed_version(self.home)
        if version is None:
            raise MedMLXError(f"The update failed; see {self.log_path('update')}")
        return version

    def check_metal(self) -> None:
        """Ask ``medmlx runtime`` whether MLX reaches the GPU."""
        if self.cancel.is_set():
            raise MedMLXCancelledError("Setup was cancelled")
        proc = subprocess.Popen(
            native_command([str(self.home.medmlx), "runtime"]),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=clean_environment(os.environ, self.home),
            start_new_session=True,
        )
        stop = threading.Event()
        timed_out = threading.Event()

        def watch() -> None:
            deadline = 300.0
            elapsed = 0.0
            while not stop.wait(0.2):
                elapsed += 0.2
                if self.cancel.is_set():
                    _terminate_process(proc)
                    return
                if elapsed >= deadline:
                    timed_out.set()
                    _terminate_process(proc)
                    return

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            stdout, stderr = proc.communicate()
        finally:
            stop.set()
            watcher.join()
        self._write(stdout + stderr)
        if self.cancel.is_set():
            raise MedMLXCancelledError("Setup was cancelled")
        if timed_out.is_set():
            raise MedMLXError(
                "MedMLX is installed, but the GPU check did not finish within 5 minutes. Try again."
            )
        try:
            probe: object = json.loads(stdout)
        except ValueError:
            probe = None
        mlx = cast("dict[str, object]", probe).get("mlx") if isinstance(probe, dict) else None
        if not (isinstance(mlx, dict) and cast("dict[str, object]", mlx).get("usable") is True):
            last = (stderr.strip().splitlines() or ["MLX reported no usable Metal device"])[-1]
            raise MedMLXError(f"MedMLX installed but cannot use the GPU.\n{last}")

    def uninstall(self) -> None:
        """Delete what setup created. Cached model weights and other files are kept."""
        root = self.home.root
        self._assert_managed_root(for_install=False)
        if not root.exists():
            return
        for name in (*_MANAGED_ENTRIES, INSTALL_MARKER):
            entry = root / name
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry)
            else:
                entry.unlink(missing_ok=True)
        with suppress(OSError):  # missing, or it holds files setup did not create
            root.rmdir()

    def log_path(self, name: str) -> Path:
        return self.home.logs / f"{name}.log"

    # -- steps --------------------------------------------------------------------------

    def _ensure_uv(self, progress: Progress) -> None:
        if self._uv_is_verified() and self._uv_version() == UV_VERSION:
            progress("Installer ready", 1.0)
            return
        target = self.home.uv.parent
        target.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.home.root) as scratch:
            archive = Path(scratch) / "uv.tar.gz"
            self._download(UV_URL, archive, progress)
            if _sha256_file(archive) != UV_SHA256:
                raise MedMLXError(
                    "The downloaded installer failed its security check and was not used. "
                    "Try again, or ask your network administrator whether a proxy changes "
                    "downloads."
                )
            with tarfile.open(archive) as tar:
                member = next(
                    (m for m in tar.getmembers() if m.isfile() and Path(m.name).name == "uv"),
                    None,
                )
                if member is None:
                    raise MedMLXError("The installer download is incomplete. Try again.")
                source = tar.extractfile(member)
                if source is None:
                    raise MedMLXError("The installer download is incomplete. Try again.")
                staged = Path(scratch) / "uv"
                with source, staged.open("wb") as out:
                    shutil.copyfileobj(source, out)
            if _sha256_file(staged) != UV_BINARY_SHA256:
                raise MedMLXError(
                    "The extracted installer failed its security check and was not used."
                )
            staged.chmod(0o755)
            os.replace(staged, self.home.uv)
        if self._uv_version() != UV_VERSION:
            raise MedMLXError(f"The downloaded installer does not run; see {self._log_name()}")

    def _uv_version(self) -> str | None:
        if not self.home.uv.exists():
            return None
        try:
            result = subprocess.run(
                native_command([str(self.home.uv), "--version"]),
                capture_output=True,
                text=True,
                env=clean_environment(os.environ, self.home, uv=True),
                check=False,
                timeout=15,
            )
        except subprocess.TimeoutExpired:
            return None
        words = result.stdout.split()
        return words[1] if result.returncode == 0 and len(words) > 1 else None

    def _download(self, url: str, path: Path, progress: Progress) -> None:
        self._write(f"GET {url}\n")

        def report(done: int, total: int) -> None:
            if self.cancel.is_set():
                raise MedMLXCancelledError("Setup was cancelled")
            progress(
                f"Downloading the installer ({done / 1e6:.0f} of {total / 1e6:.0f} MB)"
                if total
                else "Downloading the installer",
                min(done / total, 1.0) if total else None,
            )

        try:
            if sys.platform == "darwin":
                _curl_download(url, path, report)
            else:
                with urllib.request.urlopen(url, timeout=60) as response, path.open("wb") as out:
                    total = int(response.headers.get("Content-Length") or 0)
                    while chunk := response.read(1 << 16):
                        out.write(chunk)
                        report(out.tell(), total)
        except OSError as error:
            raise MedMLXError(
                f"Could not download the installer. Check the internet connection.\n{error}"
            ) from error

    def _run(self, command: list[str], progress: Progress) -> None:
        """Run a uv command, streaming its lines to the log and the status line."""
        if self.cancel.is_set():
            raise MedMLXCancelledError("Setup was cancelled")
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
            start_new_session=True,
        )
        lines: list[str] = []
        stop = threading.Event()

        def watch_cancel() -> None:
            while not stop.wait(0.2):
                if self.cancel.is_set():
                    _terminate_process(proc)
                    return

        watcher = threading.Thread(target=watch_cancel, daemon=True)
        watcher.start()
        try:
            with cast("IO[str]", proc.stdout) as stdout:
                for line in stdout:
                    self._write(line)
                    lines.append(line.rstrip())
                    text = _uv_status(line)
                    if text:
                        progress(text, None)
            proc.wait()  # Keep cancellation active if the child closes stdout early.
        finally:
            stop.set()
            watcher.join()
            _terminate_process(proc)
            proc.wait()
        if self.cancel.is_set():
            raise MedMLXCancelledError("Setup was cancelled")
        if proc.returncode != 0:
            detail = "\n".join(line for line in lines[-12:] if line)
            if command[1:3] == ["python", "install"]:
                summary = f"Python could not be installed (exit {proc.returncode})."
            elif "--upgrade" in command:
                summary = f"The update failed (exit {proc.returncode})."
            elif command[1:3] == ["tool", "install"]:
                summary = f"MedMLX could not be installed (exit {proc.returncode})."
            else:
                summary = f"{command[1]} {command[2]} failed (exit {proc.returncode})."
            raise MedMLXError(f"{summary}\n{detail}" if detail else summary)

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


def _curl_download(url: str, path: Path, report: Callable[[int, int], None]) -> None:
    """Download ``url`` with curl, calling ``report(done, total)`` in bytes as it runs.

    An exception from ``report`` stops curl. ``total`` is 0 until the server sends it.
    """
    headers = path.with_name(f"{path.name}.headers")
    command = [
        *_CURL,
        *("--connect-timeout", "30"),
        *("--speed-limit", "1", "--speed-time", "60"),  # give up after a minute of silence
        *("--dump-header", str(headers)),
        *("--output", str(path)),
        url,
    ]
    with subprocess.Popen(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        env=clean_environment(os.environ),
    ) as proc:
        running = True
        while running:
            try:
                proc.wait(timeout=0.2)
                running = False
            except subprocess.TimeoutExpired:
                pass
            sent = headers.read_text(encoding="latin-1") if headers.exists() else ""
            # A redirect comes first, so the last length is the file's.
            lengths = re.findall(r"(?im)^content-length:\s*(\d+)", sent)
            try:
                report(path.stat().st_size if path.exists() else 0, int((lengths or [0])[-1]))
            except BaseException:
                proc.kill()
                raise
        error = cast("IO[str]", proc.stderr).read().strip()
    if proc.returncode:
        raise OSError(error or f"curl failed (exit {proc.returncode})")


def _uv_status(line: str) -> str:
    """The uv summary lines worth showing ("Resolved 120 packages in 1.2s", ...), else empty."""
    text = line.strip()
    return text if text.startswith(("Resolved", "Prepared", "Installed", "Downloading")) else ""
