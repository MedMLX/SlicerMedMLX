"""3D Slicer module that installs MedMLX, runs its segmentation models and imports the masks."""

from __future__ import annotations

import queue
import shutil
import tempfile
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast

import ctk
import qt
import slicer
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule,
    ScriptedLoadableModuleLogic,
    ScriptedLoadableModuleTest,
    ScriptedLoadableModuleWidget,
)

from MedMLXLib.client import (
    TIERS,
    InputOption,
    JobResult,
    LabelInfo,
    McpHttpClient,
    MedMLXCancelledError,
    MedMLXError,
    ModelDetails,
    ModelInfo,
    build_run_arguments,
    color_for_label,
    label_infos,
    parse_extra_arguments,
    parse_text_value,
    run_model,
    select_mask,
)
from MedMLXLib.install import (
    INSTALL_STEPS,
    Home,
    Installer,
    default_home,
    find_medmlx,
    free_disk_bytes,
    installed_version,
    latest_version,
    memory_bytes,
    platform_problem,
    version_key,
)
from MedMLXLib.server import LocalServer

if TYPE_CHECKING:
    from slicer.ScriptedLoadableModule import ModuleParent

DEFAULT_MODEL = "totalsegmentator"
# Arguments the module passes unless Options sets them, with the note the panel shows.
# TotalSegmentator's standard mode runs five 1.5 mm models (about 10 s on an M5 Max);
# fast mode runs one 3 mm model with the same structures in about 2 s.
MODEL_DEFAULTS: dict[str, tuple[dict[str, object], str]] = {
    "totalsegmentator": (
        {"mode": "fast"},
        'Runs in fast mode (3 mm). For full 1.5 mm detail, enter {"mode": "standard"} in Options.',
    ),
}
# medmlx 0.14.0 [segment,mcp] with Python 3.13 and uv: 0.9 GB downloaded, 1.7 GB on disk.
INSTALL_DOWNLOAD_GB = 1
INSTALL_FREE_GB = 10  # install plus room for the first model weights
_ACTION = "#ae2038"
_ACTION_HOVER = "#c32943"
_SETTINGS = "MedMLX"
_LABEL_WIDTH = 64

# One server per Slicer process: new widgets reuse it.
_servers: dict[Path, LocalServer] = {}


def _server(home: Home) -> LocalServer:
    return _servers.setdefault(home.root, LocalServer(home))


class MedMLX(ScriptedLoadableModule):
    """Module descriptor."""

    def __init__(self, parent: ModuleParent) -> None:
        super().__init__(parent)
        self.parent.title = "MedMLX"
        self.parent.categories = ["Segmentation"]
        self.parent.dependencies = []
        self.parent.contributors = ["Joseph Sandoval (UTMB)", "Alfredo Sandoval Jr."]
        self.parent.helpText = (
            "Run MedMLX medical imaging models on Apple silicon and import their masks "
            'as segmentations. See <a href="https://medmlx.org">medmlx.org</a>.'
        )
        self.parent.acknowledgementText = "MedMLX open-source medical imaging runtime."


class MedMLXLogic(ScriptedLoadableModuleLogic):
    """Slicer-side work: volume export and segmentation import."""

    def exportVolume(self, volume_node: slicer.vtkMRMLScalarVolumeNode, path: Path) -> None:
        """Write the volume to NIfTI with Slicer's own writer.

        The writer converts Slicer's RAS to NIfTI orientation itself, so no affine math is
        done here. The volume's own grid is written (parent transform not applied).
        """
        if not slicer.util.exportNode(volume_node, str(path)) or not path.is_file():
            raise MedMLXError(f"Slicer could not write {volume_node.GetName()} to {path}")

    def importMask(
        self,
        mask_path: Path,
        labels: dict[int, LabelInfo],
        reference_volume: slicer.vtkMRMLScalarVolumeNode,
        target: slicer.vtkMRMLSegmentationNode | None,
        name: str,
    ) -> slicer.vtkMRMLSegmentationNode:
        """Load the mask with Slicer's NIfTI reader and import it as segments.

        Segment names and colors come from a color table on the label map, which
        ImportLabelmapToSegmentationNode reads. A new segmentation takes the input
        volume's grid and parent transform, so the mask lands exactly on the volume.
        """
        labelmap = slicer.util.loadLabelVolume(str(mask_path))
        table = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLColorTableNode", "MedMLXLabels")
        try:
            top = max(labels, default=0)
            table.SetTypeToUser()
            table.SetNumberOfColors(top + 1)
            table.SetColor(0, "Background", 0.0, 0.0, 0.0, 0.0)
            for value in range(1, top + 1):
                info = labels.get(value)
                red, green, blue = info.color if info else color_for_label(value)
                label = info.name if info else f"label_{value}"
                table.SetColor(value, label, red, green, blue, 1.0)
            labelmap.GetDisplayNode().SetAndObserveColorNodeID(table.GetID())

            segmentation = target
            if segmentation is None:
                segmentation = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", name)
                segmentation.CreateDefaultDisplayNodes()
                segmentation.SetReferenceImageGeometryParameterFromVolumeNode(reference_volume)
                segmentation.SetAndObserveTransformNodeID(reference_volume.GetTransformNodeID())
            if not slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(
                labelmap, segmentation
            ):
                raise MedMLXError(f"Slicer could not import {mask_path} as a segmentation")
            return segmentation
        finally:
            slicer.mrmlScene.RemoveNode(labelmap)
            slicer.mrmlScene.RemoveNode(table)


def _is_dark() -> bool:
    return slicer.app.palette().color(qt.QPalette.Window).lightness() < 128


def _muted() -> str:
    return "#a1a1a6" if _is_dark() else "#6e6e73"


def _format_seconds(seconds: float) -> str:
    whole = int(seconds)
    return f"{whole // 60}:{whole % 60:02d}"


def _style_sheet() -> str:
    track = "rgba(128, 128, 128, 0.28)"
    return f"""
QPushButton#medmlxPrimary {{
    background-color: {_ACTION}; color: #ffffff; border: none; border-radius: 6px;
    padding: 7px 18px; font-weight: 600;
}}
QPushButton#medmlxPrimary:hover {{ background-color: {_ACTION_HOVER}; }}
QPushButton#medmlxPrimary:pressed {{ background-color: #8f1a2e; }}
QPushButton#medmlxPrimary:disabled {{
    background-color: rgba(174, 32, 56, 0.35); color: rgba(255, 255, 255, 0.75);
}}
QProgressBar#medmlxProgress {{
    border: none; border-radius: 3px; background: {track};
    min-height: 6px; max-height: 6px;
}}
QProgressBar#medmlxProgress::chunk {{ background-color: {_ACTION}; border-radius: 3px; }}
QFrame#medmlxCard {{
    border: 1px solid rgba(128, 128, 128, 0.30); border-radius: 8px;
}}
QFrame#medmlxCard QLabel {{ border: none; }}
"""


_PILL = {
    "ok": ("#34c759", "rgba(52, 199, 89, 0.16)"),
    "busy": ("#ff9f0a", "rgba(255, 159, 10, 0.16)"),
    "off": ("#8e8e93", "rgba(142, 142, 147, 0.18)"),
    "error": ("#ff453a", "rgba(255, 69, 58, 0.16)"),
}


class MedMLXWidget(ScriptedLoadableModuleWidget):
    """Panel: install MedMLX once, then pick a model and volumes and import the mask."""

    def __init__(self, parent: qt.QWidget | None = None) -> None:
        ScriptedLoadableModuleWidget.__init__(self, parent)
        self.logic = MedMLXLogic()
        self.home = default_home()
        self.server = _server(self.home)
        self._calls: queue.Queue[Callable[[], None]] = queue.Queue()
        self._timer = qt.QTimer()
        self._cancel = threading.Event()
        self._busy = ""  # "", "check", "install", "update", "run"
        self._models: list[ModelInfo] = []
        self._details: dict[str, ModelDetails] = {}
        self._inputWidgets: dict[str, slicer.qMRMLNodeComboBox] = {}
        self._paramWidgets: dict[str, qt.QLineEdit] = {}
        self._runDir: Path | None = None
        self._runVolumeId = ""
        self._runModel: ModelDetails | None = None
        self._runStarted = 0.0
        self._runText = ""
        self._installStep = -1
        self._lastSegmentation: slicer.vtkMRMLSegmentationNode | None = None
        self._version: str | None = None
        self._errorDetail = ""
        self._settings = qt.QSettings()

    # ------------------------------------------------------------------ layout

    def setup(self) -> None:
        """Build the panel and check the install in the background."""
        super().setup()
        self.layout.setSpacing(10)
        root = qt.QWidget()
        root.setStyleSheet(_style_sheet())
        self.layout.addWidget(root)
        column = qt.QVBoxLayout(root)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(12)

        column.addLayout(self._buildHeader())
        self.errorBanner = self._buildErrorBanner()
        column.addWidget(self.errorBanner)
        self.setupCard = self._buildSetupCard()
        column.addWidget(self.setupCard)
        self.runCard = self._buildRunCard()
        column.addWidget(self.runCard)
        self.advancedBox = self._buildAdvanced()
        column.addWidget(self.advancedBox)
        self.layout.addStretch(1)

        self._timer.setInterval(100)
        self._timer.timeout.connect(self._tick)
        self._timer.start()
        slicer.app.aboutToQuit.connect(self.server.stop)
        self._showState("checking")
        self._check()

    def _buildHeader(self) -> qt.QHBoxLayout:
        row = qt.QHBoxLayout()
        row.setSpacing(10)
        icon = qt.QLabel()
        pixmap = qt.QPixmap(self.resourcePath("Icons/MedMLX.png"))
        icon.setPixmap(pixmap.scaled(40, 40, qt.Qt.KeepAspectRatio, qt.Qt.SmoothTransformation))
        row.addWidget(icon)
        titles = qt.QVBoxLayout()
        titles.setSpacing(0)
        title = qt.QLabel(
            '<span style="font-size:17pt; font-weight:700;">'
            f'<span style="color:{_ACTION};">Med</span>MLX</span>'
        )
        title.setTextFormat(qt.Qt.RichText)
        subtitle = qt.QLabel("Medical imaging models on Apple silicon")
        subtitle.setStyleSheet(f"color: {_muted()};")
        titles.addWidget(title)
        titles.addWidget(subtitle)
        row.addLayout(titles)
        row.addStretch(1)
        self.pill = qt.QLabel()
        self.pill.setAlignment(qt.Qt.AlignCenter)
        row.addWidget(self.pill)
        return row

    def _buildErrorBanner(self) -> qt.QFrame:
        banner = qt.QFrame()
        banner.setObjectName("medmlxCard")
        banner.setStyleSheet(
            "QFrame#medmlxCard { border: 1px solid rgba(255, 69, 58, 0.55);"
            " border-radius: 8px; background: rgba(255, 69, 58, 0.08); }"
        )
        row = qt.QHBoxLayout(banner)
        row.setContentsMargins(12, 10, 12, 10)
        self.errorLabel = qt.QLabel()
        self.errorLabel.setWordWrap(True)
        self.errorLabel.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
        row.addWidget(self.errorLabel, 1)
        self.errorDetails = qt.QPushButton("Details")
        self.errorDetails.clicked.connect(self._showErrorDetails)
        row.addWidget(self.errorDetails)
        banner.setVisible(False)
        return banner

    def _card(self, heading: str) -> tuple[qt.QFrame, qt.QVBoxLayout]:
        card = qt.QFrame()
        card.setObjectName("medmlxCard")
        body = qt.QVBoxLayout(card)
        body.setContentsMargins(14, 12, 14, 14)
        body.setSpacing(10)
        title = qt.QLabel(heading)
        title.setStyleSheet("font-weight: 600; font-size: 13pt;")
        body.addWidget(title)
        return card, body

    def _buildSetupCard(self) -> qt.QFrame:
        card, body = self._card("Set up MedMLX")
        self.setupText = qt.QLabel(
            "MedMLX runs medical imaging models on this Mac's GPU. Setup downloads about "
            f"{INSTALL_DOWNLOAD_GB} GB into its own folder and leaves Slicer unchanged. "
            "Each model downloads its weights the first time you run it."
        )
        self.setupText.setWordWrap(True)
        body.addWidget(self.setupText)

        self.installButton = qt.QPushButton("Install MedMLX")
        self.installButton.setObjectName("medmlxPrimary")
        self.installButton.setCursor(qt.QCursor(qt.Qt.PointingHandCursor))
        self.installButton.clicked.connect(self.onInstall)
        body.addWidget(self.installButton)

        self.installProgress = qt.QProgressBar()
        self.installProgress.setObjectName("medmlxProgress")
        self.installProgress.setTextVisible(False)
        self.installProgress.setRange(0, 1000)
        body.addWidget(self.installProgress)

        steps = qt.QVBoxLayout()
        steps.setSpacing(4)
        self.stepLabels: list[qt.QLabel] = []
        for _step in INSTALL_STEPS:
            label = qt.QLabel()
            label.setTextFormat(qt.Qt.RichText)
            self.stepLabels.append(label)
            steps.addWidget(label)
        body.addLayout(steps)

        self.installFooter = qt.QWidget()
        footer = qt.QHBoxLayout(self.installFooter)
        footer.setContentsMargins(0, 0, 0, 0)
        self.installStatus = qt.QLabel()
        self.installStatus.setWordWrap(True)
        self.installStatus.setStyleSheet(f"color: {_muted()};")
        footer.addWidget(self.installStatus, 1)
        self.installCancel = qt.QPushButton("Cancel")
        self.installCancel.clicked.connect(self.onCancel)
        footer.addWidget(self.installCancel)
        body.addWidget(self.installFooter)
        self._setInstallSteps(-1)
        return card

    def _form(self) -> qt.QFormLayout:
        form = qt.QFormLayout()
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(8)
        form.setFieldGrowthPolicy(qt.QFormLayout.AllNonFixedFieldsGrow)
        return form

    @staticmethod
    def _formLabel(text: str) -> qt.QLabel:
        """A row label of fixed width, so the fields of every form in the card line up."""
        label = qt.QLabel(text)
        label.setMinimumWidth(_LABEL_WIDTH)
        return label

    def _buildRunCard(self) -> qt.QFrame:
        card, body = self._card("Segment")
        modelForm = self._form()
        modelRow = qt.QHBoxLayout()
        self.modelCombo = qt.QComboBox()
        self.modelCombo.setSizeAdjustPolicy(qt.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.modelCombo.setMinimumContentsLength(12)
        self.modelCombo.currentIndexChanged.connect(self._onModelChanged)
        modelRow.addWidget(self.modelCombo, 1)
        self.showAllCheck = qt.QCheckBox("All")
        self.showAllCheck.toolTip = "Include benchmark and research models"
        self.showAllCheck.toggled.connect(self._onShowAll)
        modelRow.addWidget(self.showAllCheck)
        modelForm.addRow(self._formLabel("Model"), modelRow)
        body.addLayout(modelForm)

        self.modelInfo = qt.QLabel()
        self.modelInfo.setWordWrap(True)
        self.modelInfo.setTextFormat(qt.Qt.RichText)
        self.modelInfo.setContentsMargins(_LABEL_WIDTH + 10, 0, 0, 2)
        body.addWidget(self.modelInfo)

        # Shown only for models that take their images more than one way (MRI or CT).
        self.optionRow = qt.QWidget()
        optionForm = self._form()
        optionForm.setContentsMargins(0, 0, 0, 0)
        self.optionRow.setLayout(optionForm)
        self.optionCombo = qt.QComboBox()
        self.optionCombo.currentIndexChanged.connect(self._onOptionChanged)
        optionForm.addRow(self._formLabel("Input"), self.optionCombo)
        self.optionRow.setVisible(False)
        body.addWidget(self.optionRow)

        self.inputsForm = self._form()
        body.addLayout(self.inputsForm)

        outputForm = self._form()
        self.outputSelector = slicer.qMRMLNodeComboBox()
        self.outputSelector.nodeTypes = ["vtkMRMLSegmentationNode"]
        self.outputSelector.noneEnabled = True
        self.outputSelector.noneDisplay = "New segmentation"
        self.outputSelector.addEnabled = False
        self.outputSelector.removeEnabled = False
        self.outputSelector.setMRMLScene(slicer.mrmlScene)
        outputForm.addRow(self._formLabel("Output"), self.outputSelector)
        self.optionsEdit = qt.QLineEdit()
        self.optionsEdit.setPlaceholderText("Optional model arguments as JSON")
        self.optionsEdit.setClearButtonEnabled(True)
        self.optionsEdit.toolTip = "Extra model arguments; the model's documentation lists them"
        outputForm.addRow(self._formLabel("Options"), self.optionsEdit)
        body.addLayout(outputForm)

        buttons = qt.QHBoxLayout()
        self.runButton = qt.QPushButton("Run")
        self.runButton.setObjectName("medmlxPrimary")
        self.runButton.setCursor(qt.QCursor(qt.Qt.PointingHandCursor))
        self.runButton.clicked.connect(self.onRun)
        buttons.addWidget(self.runButton, 1)
        self.runCancel = qt.QPushButton("Cancel")
        self.runCancel.clicked.connect(self.onCancel)
        self.runCancel.setVisible(False)
        buttons.addWidget(self.runCancel)
        body.addLayout(buttons)

        self.runProgress = qt.QProgressBar()
        self.runProgress.setObjectName("medmlxProgress")
        self.runProgress.setTextVisible(False)
        self.runProgress.setVisible(False)
        body.addWidget(self.runProgress)

        statusRow = qt.QHBoxLayout()
        self.runStatus = qt.QLabel()
        self.runStatus.setWordWrap(True)
        self.runStatus.setTextFormat(qt.Qt.RichText)
        statusRow.addWidget(self.runStatus, 1)
        self.show3DButton = qt.QPushButton("Show 3D")
        self.show3DButton.toolTip = "Build surfaces and show the segments in the 3D view"
        self.show3DButton.clicked.connect(self.onShow3D)
        self.show3DButton.setVisible(False)
        statusRow.addWidget(self.show3DButton)
        body.addLayout(statusRow)
        return card

    def _buildAdvanced(self) -> ctk.ctkCollapsibleButton:
        box = ctk.ctkCollapsibleButton()
        box.text = "MedMLX install"
        box.collapsed = True
        column = qt.QVBoxLayout(box)
        column.setSpacing(8)
        self.installInfo = qt.QLabel()
        self.installInfo.setWordWrap(True)
        self.installInfo.setTextFormat(qt.Qt.RichText)
        self.installInfo.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
        column.addWidget(self.installInfo)
        buttons = qt.QHBoxLayout()
        self.updateButton = qt.QPushButton("Check for updates")
        self.updateButton.clicked.connect(self.onUpdate)
        self.logButton = qt.QPushButton("Logs")
        self.logButton.toolTip = "Open the folder with the install and server logs"
        self.logButton.clicked.connect(self.onOpenLogs)
        self.restartButton = qt.QPushButton("Restart")
        self.restartButton.toolTip = "Restart the MedMLX server"
        self.restartButton.clicked.connect(self.onRestart)
        self.uninstallButton = qt.QPushButton("Uninstall")
        self.uninstallButton.clicked.connect(self.onUninstall)
        for button in (self.updateButton, self.logButton, self.restartButton, self.uninstallButton):
            buttons.addWidget(button)
        column.addLayout(buttons)
        return box

    def cleanup(self) -> None:
        """Stop work started by this panel. The server stops when Slicer quits."""
        self._cancel.set()
        self._timer.stop()
        self._removeRunDir()

    # ------------------------------------------------------------------ worker plumbing

    def _post(self, call: Callable[[], None]) -> None:
        """Queue ``call`` for the main thread; worker threads never touch Qt or MRML."""
        self._calls.put(call)

    def _work(self, kind: str, task: Callable[[], None]) -> None:
        self._busy = kind
        self._cancel = threading.Event()

        def body() -> None:
            try:
                task()
            except MedMLXCancelledError:
                self._post(lambda: self._failed(kind, "Cancelled.", "", cancelled=True))
            except MedMLXError as error:
                text = str(error)
                self._post(lambda: self._failed(kind, text.splitlines()[0], text))
            except Exception:  # shown to the user with the traceback, never swallowed
                detail = traceback.format_exc()
                self._post(lambda: self._failed(kind, "Something went wrong.", detail))

        threading.Thread(target=body, daemon=True).start()

    def _tick(self) -> None:
        while True:
            try:
                call = self._calls.get_nowait()
            except queue.Empty:
                break
            call()
        if self._busy == "run" and self._runStarted:
            self._showRunText()

    # ------------------------------------------------------------------ states

    def _showState(self, state: str, detail: str = "") -> None:
        """Show one of: checking, unsupported, absent, installing, starting, ready, error."""
        pills = {
            "checking": ("busy", "Checking"),
            "unsupported": ("error", "Not supported"),
            "absent": ("off", "Not installed"),
            "installing": ("busy", "Installing"),
            "updating": ("busy", "Updating"),
            "starting": ("busy", "Starting"),
            "ready": ("ok", "Ready"),
            "running": ("busy", "Running"),
            "error": ("error", "Error"),
        }
        tone, text = pills[state]
        color, background = _PILL[tone]
        self.pill.setText(f"\u25cf {text}")
        self.pill.setStyleSheet(
            f"color: {color}; background: {background}; border-radius: 10px;"
            " padding: 3px 10px; font-weight: 600;"
        )
        installing = state == "installing"
        installed = self._version is not None or bool(self._models)
        self.setupCard.setVisible(
            not installed and state in ("absent", "installing", "unsupported", "error")
        )
        self.installButton.setVisible(state in ("absent", "error"))
        self.installButton.setEnabled(state != "unsupported")
        self.installProgress.setVisible(installing)
        self.installFooter.setVisible(installing or state == "error")
        self.installCancel.setVisible(installing)
        for label in self.stepLabels:
            label.setVisible(installing)
        if state == "unsupported":
            self.setupText.setText(detail)
        ready = state in ("ready", "running")
        self.runCard.setEnabled(ready)
        self.runCard.setVisible(installed or state in ("starting", "checking"))
        idle = state in ("ready", "error")
        for button in (self.updateButton, self.uninstallButton):
            button.setEnabled(idle and self._version is not None)
        self.restartButton.setEnabled(idle and (self.server.owned or self._version is not None))
        self.advancedBox.setVisible(installed)
        self._refreshInstallInfo()

    def _showError(self, summary: str, detail: str) -> None:
        self._errorDetail = detail
        self.errorLabel.setText(summary)
        self.errorDetails.setVisible(bool(detail) and detail.strip() != summary.strip())
        self.errorBanner.setVisible(True)

    def _clearError(self) -> None:
        self.errorBanner.setVisible(False)
        self._errorDetail = ""

    def _showErrorDetails(self) -> None:
        box = qt.QMessageBox(slicer.util.mainWindow())
        box.setWindowTitle("MedMLX")
        box.setIcon(qt.QMessageBox.Warning)
        box.setText(self.errorLabel.text)
        box.setDetailedText(self._errorDetail)
        box.exec()

    def _failed(self, kind: str, summary: str, detail: str, *, cancelled: bool = False) -> None:
        self._busy = ""
        self._runStarted = 0.0
        if kind == "run":
            self._removeRunDir()
            self._setRunning(False)
            self.runStatus.setText(
                f'<span style="color:{_muted()}">Cancelled.</span>' if cancelled else ""
            )
            self._showState("ready" if self.server.alive() else "error")
        elif kind == "install":
            self._showState("absent" if cancelled else "error")
            if not cancelled:
                for label in self.stepLabels:
                    label.setVisible(True)
                self._setInstallSteps(self._installStep, failed=True)
            self.installButton.setText("Install MedMLX" if cancelled else "Try again")
        else:
            self._showState("ready" if self._models else "error")
        if not cancelled:
            self._showError(summary, detail)

    def _refreshInstallInfo(self) -> None:
        muted = _muted()
        lines: list[str] = []
        if self._version:
            lines.append(f"<b>MedMLX {self._version}</b>")
        if self.server.executable is not None:
            where = (
                "private install"
                if self.server.executable == self.home.medmlx
                else str(self.server.executable)
            )
            lines.append(f'<span style="color:{muted}">Command: {where}</span>')
        if self._models:
            owner = "started by Slicer" if self.server.owned else "already running"
            lines.append(
                f'<span style="color:{muted}">Server 127.0.0.1:{self.server.port} ({owner})</span>'
            )
        lines.append(f'<span style="color:{muted}">Folder: {self.home.root}</span>')
        self.installInfo.setText("<br>".join(lines))

    # ------------------------------------------------------------------ startup

    def _check(self) -> None:
        """Find an install or running server, start the server and list the models."""

        def task() -> None:
            problem = platform_problem()
            if problem:
                self._post(lambda: self._unsupported(problem))
                return
            version = installed_version(self.home)
            executable = find_medmlx(self.home)
            if executable is None and not McpHttpClient(self.server.endpoint).ping():
                self._post(lambda: self._absent())
                return
            self._post(lambda: self._starting(version))
            self.server.connect_or_start(executable, self._cancel)
            models = McpHttpClient(self.server.endpoint).list_models()
            self._post(lambda: self._ready(models))

        self._work("check", task)

    def _unsupported(self, problem: str) -> None:
        self._busy = ""
        self._showState("unsupported", problem)

    def _absent(self) -> None:
        self._busy = ""
        self._version = None
        self._showState("absent")

    def _starting(self, version: str | None) -> None:
        self._version = version
        self._showState("starting")
        self.runStatus.setText(f'<span style="color:{_muted()}">Starting MedMLX…</span>')

    def _ready(self, models: list[ModelInfo]) -> None:
        self._busy = ""
        self._models = models
        self._clearError()
        self.runStatus.setText("")
        self._fillModels()
        self._showState("ready")

    # ------------------------------------------------------------------ install

    def _setInstallSteps(self, current: int, failed: bool = False) -> None:
        self._installStep = current
        muted = _muted()
        for index, (label, step) in enumerate(zip(self.stepLabels, INSTALL_STEPS)):
            if index < current:
                mark, color, weight = "\u2713", "#34c759", "normal"
            elif index == current:
                mark, color, weight = (
                    ("\u2715", "#ff453a", "600") if failed else ("\u25cf", _ACTION, "600")
                )
            else:
                mark, color, weight = "\u25cb", muted, "normal"
            text_color = muted if index > current else ""
            style = f"color:{text_color};" if text_color else ""
            label.setText(
                f'<span style="color:{color}">{mark}</span>&nbsp;&nbsp;'
                f'<span style="{style} font-weight:{weight}">{step.title}</span>'
            )

    def onInstall(self) -> None:
        """Install MedMLX privately, start its server and list its models."""
        if self._busy:
            return
        free = free_disk_bytes(self.home.root)
        if free < INSTALL_FREE_GB * 1e9:
            self._showError(
                f"Setup needs about {INSTALL_FREE_GB} GB of free disk space; "
                f"{free / 1e9:.1f} GB is free.",
                "",
            )
            return
        self._clearError()
        self._showState("installing")
        self.installButton.setText("Install MedMLX")
        self.installStatus.setText("Starting…")
        self.installProgress.setValue(0)
        self._setInstallSteps(0)
        installer = Installer(self.home, threading.Event())
        steps = len(INSTALL_STEPS)

        def on_step(index: int) -> None:
            def show() -> None:
                self._setInstallSteps(index)
                self.installProgress.setValue(int(1000 * index / steps))

            self._post(show)

        def progress(text: str, fraction: float | None) -> None:
            def show() -> None:
                self.installStatus.setText(text)
                if fraction is not None:
                    step = self.installProgress.value * steps // 1000
                    self.installProgress.setValue(int(1000 * (step + fraction) / steps))

            self._post(show)

        def task() -> None:
            installer.cancel = self._cancel
            version = installer.install(on_step, progress)
            self._post(lambda: self._installed(version))
            self.server.connect_or_start(self.home.medmlx, self._cancel)
            models = McpHttpClient(self.server.endpoint).list_models()
            self._post(lambda: self._ready(models))

        self._work("install", task)

    def _installed(self, version: str) -> None:
        self._version = version
        self._setInstallSteps(len(INSTALL_STEPS))
        self.installProgress.setValue(1000)
        self.installStatus.setText(f"MedMLX {version} installed.")
        self._showState("starting")

    # ------------------------------------------------------------------ models

    def _fillModels(self) -> None:
        """List models by tier: recommended first, then specialist, then (with All) the rest."""
        previous = self._selectedModelId() or self._settings.value(
            f"{_SETTINGS}/model", DEFAULT_MODEL
        )
        tiers = TIERS if self.showAllCheck.isChecked() else TIERS[:2]
        self.modelCombo.blockSignals(True)
        self.modelCombo.clear()
        for tier in tiers:
            group = sorted(
                (m for m in self._models if m.tier == tier), key=lambda m: m.label.lower()
            )
            if not group:
                continue
            if self.modelCombo.count:
                self.modelCombo.insertSeparator(self.modelCombo.count)
            for model in group:
                self.modelCombo.addItem(model.label, model.id)
                self.modelCombo.setItemData(
                    self.modelCombo.count - 1, model.summary, qt.Qt.ToolTipRole
                )
        index = self.modelCombo.findData(previous)
        self.modelCombo.setCurrentIndex(max(index, 0))
        self.modelCombo.blockSignals(False)
        self._onModelChanged()

    def _onShowAll(self, _checked: bool) -> None:
        self._fillModels()

    def _onOptionChanged(self, _index: int) -> None:
        self._buildInputs()

    def _selectedModelId(self) -> str:
        # PythonQt exposes Qt properties, so currentData would be the value, not a method.
        data = self.modelCombo.itemData(self.modelCombo.currentIndex)
        return data if isinstance(data, str) else ""

    def _onModelChanged(self, *_args: object) -> None:
        model_id = self._selectedModelId()
        if not model_id:
            return
        self._settings.setValue(f"{_SETTINGS}/model", model_id)
        details = self._details.get(model_id)
        if details is not None:
            self._showModel(details)
            return
        self.modelInfo.setText(f'<span style="color:{_muted()}">Loading…</span>')
        endpoint = self.server.endpoint

        def work() -> None:
            try:
                details = McpHttpClient(endpoint).describe(model_id)
            except MedMLXError as error:
                text = str(error)
                self._post(
                    lambda: self.modelInfo.setText(f'<span style="color:#ff453a">{text}</span>')
                )
                return
            self._post(lambda: self._describeDone(details))

        threading.Thread(target=work, daemon=True).start()

    def _describeDone(self, details: ModelDetails) -> None:
        self._details[details.id] = details
        if details.id == self._selectedModelId():
            self._showModel(details)

    def _showModel(self, details: ModelDetails) -> None:
        muted = _muted()
        facts: list[str] = []
        modalities = sorted({s.modality for o in details.options for s in o.images if s.modality})
        if modalities:
            facts.append(" or ".join(modalities))
        if details.label_count:
            facts.append(
                f"{details.label_count} structures" if details.label_count > 1 else "1 structure"
            )
        warning = ""
        if details.peak_memory_gb:
            facts.append(
                f"about {details.peak_memory_gb:.0f} GB memory"
                if details.peak_memory_gb >= 1
                else "under 1 GB memory"
            )
            ram = memory_bytes() / 1e9
            if ram and details.peak_memory_gb > 0.75 * ram:
                warning = (
                    f'<br><span style="color:#ff9f0a">Needs about {details.peak_memory_gb:.0f} GB;'
                    f" this Mac has {ram:.0f} GB.</span>"
                )
        summary = details.summary.rstrip(".") + "." if details.summary else ""
        note = ""
        if details.id in MODEL_DEFAULTS:
            note = f'<br><span style="color:{muted}">{MODEL_DEFAULTS[details.id][1]}</span>'
        self.modelInfo.setText(
            f'{summary}<br><span style="color:{muted}">{" · ".join(facts)}</span>{note}{warning}'
        )
        self.optionCombo.blockSignals(True)
        self.optionCombo.clear()
        for option in details.options:
            self.optionCombo.addItem(option.title)
        self.optionCombo.blockSignals(False)
        self.optionRow.setVisible(len(details.options) > 1)
        self._buildInputs()

    def _currentOption(self) -> InputOption | None:
        details = self._details.get(self._selectedModelId())
        if details is None or not details.options:
            return None
        return details.options[max(self.optionCombo.currentIndex, 0)]

    def _buildInputs(self) -> None:
        """One volume selector per image the model reads, plus required text arguments."""
        previous = {key: widget.currentNodeID for key, widget in self._inputWidgets.items()}
        while self.inputsForm.rowCount() > 0:
            self.inputsForm.removeRow(0)
        self._inputWidgets.clear()
        self._paramWidgets.clear()
        details = self._details.get(self._selectedModelId())
        option = self._currentOption()
        if details is None:
            return
        if option is None:
            self.inputsForm.addRow(
                self._formLabel(""), qt.QLabel("This model takes no image from Slicer.")
            )
        else:
            for slot in option.images:
                selector = slicer.qMRMLNodeComboBox()
                selector.nodeTypes = ["vtkMRMLScalarVolumeNode"]
                selector.noneEnabled = False
                selector.addEnabled = False
                selector.removeEnabled = False
                selector.setMRMLScene(slicer.mrmlScene)
                node = (
                    slicer.mrmlScene.GetNodeByID(previous[slot.key])
                    if previous.get(slot.key)
                    else None
                )
                selector.setCurrentNode(
                    node or self._guessVolume(slot.title, len(option.images) == 1)
                )
                selector.toolTip = f"{slot.modality} volume" if slot.modality else "Volume"
                self.inputsForm.addRow(self._formLabel(slot.title), selector)
                self._inputWidgets[slot.key] = selector
        for parameter in details.parameters:
            edit = qt.QLineEdit()
            edit.setPlaceholderText(parameter.description.split(";")[0][:80])
            edit.toolTip = parameter.description
            self.inputsForm.addRow(self._formLabel(parameter.title), edit)
            self._paramWidgets[parameter.name] = edit
        self.runButton.setText(f"Run {details.label}")
        self.runButton.setEnabled(option is not None)

    def _guessVolume(self, title: str, alone: bool) -> slicer.vtkMRMLNode | None:
        """The volume shown in the red view for a single input; a name match for sequences."""
        if alone:
            composite = (
                slicer.app.layoutManager().sliceWidget("Red").sliceLogic().GetSliceCompositeNode()
            )
            node_id = composite.GetBackgroundVolumeID()
            return slicer.mrmlScene.GetNodeByID(node_id) if node_id else None
        wanted = title.lower().replace(" ", "")
        for node in slicer.util.getNodesByClass("vtkMRMLScalarVolumeNode"):
            name = node.GetName().lower().replace("_", "").replace("-", "").replace(" ", "")
            if name.endswith(wanted) or f"{wanted}." in name or name.startswith(wanted):
                return node
        return None

    # ------------------------------------------------------------------ run

    def onRun(self) -> None:
        """Export the volumes, run the model on the server and import its mask."""
        if self._busy:
            return
        details = self._details.get(self._selectedModelId())
        option = self._currentOption()
        if details is None or option is None:
            return
        volumes: dict[str, slicer.vtkMRMLScalarVolumeNode] = {}
        for slot in option.images:
            node = cast(
                "slicer.vtkMRMLScalarVolumeNode | None", self._inputWidgets[slot.key].currentNode()
            )
            if node is None:
                self._showError(f"Choose a volume for {slot.title}.", "")
                return
            volumes[slot.key] = node
        parameters: dict[str, object] = {}
        for name, edit in self._paramWidgets.items():
            if not edit.text.strip():
                self._showError(f"Enter a value for {name.replace('_', ' ')}.", "")
                return
            parameters[name] = parse_text_value(edit.text)
        try:
            extra = {
                **MODEL_DEFAULTS.get(details.id, ({}, ""))[0],
                **parse_extra_arguments(self.optionsEdit.text),
            }
        except ValueError as error:
            self._showError(str(error), "")
            return
        self._clearError()

        run_dir = Path(tempfile.mkdtemp(prefix="medmlx-", dir=slicer.app.temporaryPath))
        images: dict[str, str] = {}
        try:
            for key, node in volumes.items():
                path = run_dir / f"{key.replace('.', '_')}.nii.gz"
                self.logic.exportVolume(node, path)
                images[key] = str(path)
            arguments = build_run_arguments(
                option, images, str(run_dir / "output"), parameters, extra
            )
        except MedMLXError as error:
            shutil.rmtree(run_dir, ignore_errors=True)
            self._showError(str(error), "")
            return

        self._runDir = run_dir
        self._runVolumeId = next(iter(volumes.values())).GetID()
        self._runModel = details
        self._runStarted = time.monotonic()
        self._setRunning(True)
        self._showState("running")

        def status(text: str, fraction: float | None) -> None:
            self._post(lambda: self._runProgress(text, fraction))

        def task() -> None:
            self.server.connect_or_start(
                self.server.executable or find_medmlx(self.home), self._cancel
            )
            result = run_model(self.server.endpoint, details.id, arguments, self._cancel, status)
            self._post(lambda: self._finish(result))

        self._work("run", task)

    def _setRunning(self, running: bool) -> None:
        self.runButton.setVisible(not running)
        self.runCancel.setVisible(running)
        self.runCancel.setEnabled(running)
        self.runProgress.setVisible(running)
        self.runProgress.setRange(0, 0)
        self.modelCombo.setEnabled(not running)
        self.showAllCheck.setEnabled(not running)
        self.show3DButton.setVisible(False)
        if running:
            self._runText = ""

    def _runProgress(self, text: str, fraction: float | None) -> None:
        if self._busy != "run":
            return
        self._runText = text
        self._showRunText()
        if fraction is None:
            self.runProgress.setRange(0, 0)
        else:
            self.runProgress.setRange(0, 1000)
            self.runProgress.setValue(int(fraction * 1000))

    def _showRunText(self) -> None:
        elapsed = _format_seconds(time.monotonic() - self._runStarted)
        label = self._runModel.label if self._runModel else "model"
        # medmlx 0.14 sends no stages; later releases send "Running inference…" and the like.
        text = {"": "Starting", "Running": f"Running {label}"}.get(self._runText, self._runText)
        self.runStatus.setText(f'{text} <span style="color:{_muted()}">· {elapsed}</span>')

    def onCancel(self) -> None:
        """Cancel the install or run in progress."""
        self._cancel.set()
        self.runCancel.setEnabled(False)
        self.installCancel.setEnabled(False)
        self.runStatus.setText(f'<span style="color:{_muted()}">Cancelling…</span>')
        self.installStatus.setText("Cancelling…")

    def _removeRunDir(self) -> None:
        if self._runDir is not None:
            shutil.rmtree(self._runDir, ignore_errors=True)
            self._runDir = None

    def _finish(self, result: JobResult) -> None:
        self._busy = ""
        seconds = time.monotonic() - self._runStarted
        self._runStarted = 0.0
        details = self._runModel
        try:
            volume = slicer.mrmlScene.GetNodeByID(self._runVolumeId)
            if volume is None:
                raise MedMLXError("The input volume was removed while the model was running.")
            role, mask_path = select_mask(result)
            name = f"{volume.GetName()} {details.label if details else 'MedMLX'}"
            segmentation = self.logic.importMask(
                Path(mask_path),
                label_infos(result, role),
                volume,
                cast("slicer.vtkMRMLSegmentationNode | None", self.outputSelector.currentNode()),
                name,
            )
        except MedMLXError as error:
            self._setRunning(False)
            self.runStatus.setText("")
            self._showError("The mask could not be imported.", str(error))
            self._showState("ready")
            return
        finally:
            self._removeRunDir()
        self._lastSegmentation = segmentation
        self._setRunning(False)
        self._showState("ready")
        count = segmentation.GetSegmentation().GetNumberOfSegments()
        noun = "segment" if count == 1 else "segments"
        self.runStatus.setText(
            f'<span style="color:#34c759">\u2713</span>&nbsp; {count} {noun}'
            f" in {_format_seconds(seconds)}"
        )
        self.show3DButton.setVisible(count > 0)
        slicer.util.setSliceViewerLayers(background=volume, fit=False)

    def onShow3D(self) -> None:
        """Build closed surfaces for the last result and center the 3D view on them."""
        segmentation = self._lastSegmentation
        if segmentation is None or slicer.mrmlScene.GetNodeByID(segmentation.GetID()) is None:
            self.show3DButton.setVisible(False)
            return
        slicer.app.setOverrideCursor(qt.QCursor(qt.Qt.WaitCursor))
        try:
            segmentation.CreateClosedSurfaceRepresentation()
        finally:
            slicer.app.restoreOverrideCursor()
        layout = slicer.app.layoutManager()
        if layout.threeDViewCount:
            layout.threeDWidget(0).threeDView().resetFocalPoint()

    # ------------------------------------------------------------------ install management

    def onUpdate(self) -> None:
        """Check PyPI for a newer MedMLX and update the private install on request."""
        if self._busy:
            return
        current = self._version or ""

        def task() -> None:
            latest = latest_version()
            self._post(lambda: self._offerUpdate(current, latest))

        self._work("update", task)

    def _offerUpdate(self, current: str, latest: str) -> None:
        self._busy = ""
        if version_key(latest) <= version_key(current):
            slicer.util.infoDisplay(
                f"MedMLX {current} is the latest version.", windowTitle="MedMLX"
            )
            return
        if not slicer.util.confirmOkCancelDisplay(
            f"Update MedMLX {current} to {latest}? Runs stop while it updates.",
            windowTitle="MedMLX",
        ):
            return
        self._showState("updating")
        installer = Installer(self.home, threading.Event())

        def task() -> None:
            installer.cancel = self._cancel
            self.server.stop()
            version = installer.upgrade(lambda _t, _f: None)
            self._post(lambda: self._starting(version))
            self.server.connect_or_start(self.home.medmlx, self._cancel)
            self._details.clear()
            models = McpHttpClient(self.server.endpoint).list_models()
            self._post(lambda: self._ready(models))

        self._work("update", task)

    def onRestart(self) -> None:
        """Stop and start the server this panel owns."""
        if self._busy:
            return
        self.server.stop()
        self._showState("starting")
        self._check()

    def onOpenLogs(self) -> None:
        self.home.logs.mkdir(parents=True, exist_ok=True)
        qt.QDesktopServices.openUrl(qt.QUrl.fromLocalFile(str(self.home.logs)))

    def onUninstall(self) -> None:
        """Remove the private install after confirmation; model weights stay cached."""
        if self._busy:
            return
        if not slicer.util.confirmOkCancelDisplay(
            f"Remove MedMLX from {self.home.root}?\n\nDownloaded model weights stay in "
            "~/.cache for other MedMLX installs.",
            windowTitle="Uninstall MedMLX",
        ):
            return
        self.server.stop()
        Installer(self.home, threading.Event()).uninstall()
        self._models = []
        self._details.clear()
        self._version = None
        self.server.executable = None
        self.modelCombo.clear()
        self._check()


class MedMLXTest(ScriptedLoadableModuleTest):
    """Round-trip test of the geometry path; needs no MedMLX server."""

    def setUp(self) -> None:
        slicer.mrmlScene.Clear(0)

    def runTest(self) -> None:
        """Export an oblique, anisotropic volume to NIfTI and reload it as a label map."""
        import numpy as np

        logic = MedMLXLogic()
        array = np.zeros((6, 8, 10), dtype=np.uint8)  # K, J, I
        array[1:3, 2:5, 3:9] = 2
        volume = slicer.util.addVolumeFromArray(array)
        volume.SetSpacing(1.5, 0.8, 2.5)
        volume.SetOrigin(-10.0, 25.0, 7.0)
        volume.SetIJKToRASDirections(0, -1, 0, 1, 0, 0, 0, 0, 1)

        with tempfile.TemporaryDirectory(prefix="medmlx-test-") as scratch:
            path = Path(scratch) / "mask.nii.gz"
            logic.exportVolume(volume, path)
            labels = {2: LabelInfo(2, "test_structure", color_for_label(2))}
            segmentation = logic.importMask(path, labels, volume, None, "MedMLXTest")

        self.assertEqual(segmentation.GetSegmentation().GetNumberOfSegments(), 1)
        segment_id = segmentation.GetSegmentation().GetNthSegmentID(0)
        self.assertEqual(
            segmentation.GetSegmentation().GetSegment(segment_id).GetName(), "test_structure"
        )
        # The segment must cover the same voxels as the source, on the same grid.
        mask = slicer.util.arrayFromSegmentBinaryLabelmap(segmentation, segment_id, volume)
        self.assertTrue(bool((mask.astype(bool) == (array == 2)).all()))
        self.delayDisplay("MedMLX geometry round trip passed")
