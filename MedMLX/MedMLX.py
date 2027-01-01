"""3D Slicer module that installs MedMLX, runs its segmentation models and imports the masks."""

from __future__ import annotations

import json
import math
import queue
import shutil
import tempfile
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

import ctk
import qt
import slicer

# Import the module, not its classes: unittest would also collect an imported test base class.
import slicer.ScriptedLoadableModule as _slm

from MedMLXLib.client import (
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
    matches_acquisition,
    parse_extra_arguments,
    parse_text_value,
    run_model,
    select_mask,
)
from MedMLXLib.install import (
    INSTALL_STEPS,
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
from MedMLXLib.server import shared_server

if TYPE_CHECKING:
    from slicer.ScriptedLoadableModule import ModuleParent

DEFAULT_MODEL = "totalsegmentator"
_MRSEGMENTATOR_DIR = Path.home() / ".cache" / "medmlx" / "mrsegmentator" / "1.2-base"
_OPTIONS_PLACEHOLDER = "Optional JSON"
_OPTIONS_TOOLTIP = "Extra model arguments as JSON, listed in the model's documentation"


@dataclass(frozen=True)
class _ModelGuide:
    """Per-model default arguments and compact sidebar hints."""

    arguments: dict[str, object] = field(default_factory=lambda: {})
    fact: str = ""
    note: str = ""
    placeholder: str = _OPTIONS_PLACEHOLDER
    tooltip: str = _OPTIONS_TOOLTIP


# TotalSegmentator's standard mode runs five 1.5 mm models. Fast mode runs one 3 mm model
# with the same structures.
MODEL_GUIDES: dict[str, _ModelGuide] = {
    "totalsegmentator": _ModelGuide(
        arguments={"mode": "fast"},
        note="Fast 3 mm. See Options for 1.5 mm.",
        placeholder='{"mode": "standard"} for 1.5 mm',
    ),
    "medsam2": _ModelGuide(
        fact="CT lesions",
        note="Enter a box or point in Options.",
        placeholder="Box or point as JSON",
        tooltip=(
            'Example: {"box_xyxy_pixels": [100, 120, 180, 200], "frame_index": 50}. '
            "Slices count from 0."
        ),
    ),
    "nninteractive": _ModelGuide(
        note="Enter a point or box in Options.",
        placeholder="Point or box as JSON",
        tooltip=(
            'Example: {"points_voxels": [[128, 128, 48]], "point_labels": [1]}. '
            "Uses voxel (IJK) coordinates."
        ),
    ),
    "mrsegmentator": _ModelGuide(
        note="Needs local weights. Set weights_path in Options.",
        tooltip="Default folder: ~/.cache/medmlx/mrsegmentator/1.2-base",
    ),
    "sam3": _ModelGuide(
        note="Enter a text prompt in Options.",
        placeholder='{"prompt": "lesion"}',
    ),
    "biomedparse": _ModelGuide(
        note="Set the scan type in Options.",
        placeholder='{"modality": "ct", "ct_site": "abdomen"}',
        tooltip='For other scans: {"modality": "other"}',
    ),
}


def _guide_for(model_id: str) -> _ModelGuide:
    if model_id in MODEL_GUIDES:
        return MODEL_GUIDES[model_id]
    if model_id.startswith("biomedparse"):
        return MODEL_GUIDES["biomedparse"]
    return _ModelGuide()


def _tilde_path(path: Path) -> str:
    try:
        return f"~/{path.relative_to(Path.home())}"
    except ValueError:
        return str(path)


INSTALL_DOWNLOAD_GB = 1  # uv, Python, medmlx and its runtimes
INSTALL_FREE_GB = 10  # install plus room for the first model weights
_ACTION = "#ae2038"
_ACTION_HOVER = "#c32943"
_SETTINGS = "MedMLX"
_LABEL_WIDTH = 64


class MedMLX(_slm.ScriptedLoadableModule):
    """Module descriptor."""

    def __init__(self, parent: ModuleParent) -> None:
        super().__init__(parent)
        self.parent.title = "MedMLX"
        self.parent.categories = ["Segmentation"]
        self.parent.dependencies = []
        self.parent.contributors = ["Joseph Sandoval (UTMB)", "Alfredo Sandoval Jr."]
        self.parent.helpText = (
            "Segment medical images with MedMLX models. "
            'See <a href="https://medmlx.org">medmlx.org</a>.'
        )
        self.parent.acknowledgementText = (
            "Sandoval J, Sandoval A Jr, Saleem A. MedMLX: On-Device Medical Imaging AI for "
            "Apple Silicon. medRxiv. 2026. doi:10.64898/2026.10.28.26366762"
        )


class MedMLXLogic(_slm.ScriptedLoadableModuleLogic):
    """Slicer-side work: volume export and segmentation import."""

    @staticmethod
    def sourceSlicesReversed(volume: slicer.vtkMRMLScalarVolumeNode) -> bool:
        """Check whether Slicer reversed a local NIfTI's K axis on load."""
        storage = volume.GetStorageNode()
        filename = storage.GetFullNameFromFileName() if storage else None
        if not filename or not filename.lower().endswith((".nii", ".nii.gz")):
            return False
        if not Path(filename).is_file():
            return False
        import SimpleITK as sitk
        import vtk

        current = vtk.vtkMatrix4x4()
        volume.GetIJKToRASMatrix(current)
        if not volume.IsIJKCoordinateSystemRightHanded(current):
            return False
        reader = sitk.ImageFileReader()
        reader.SetImageIO("NiftiImageIO")
        reader.SetFileName(filename)
        try:
            reader.ReadImageInformation()
        except RuntimeError:
            return False  # The in-memory volume is still usable.
        size = reader.GetSize()
        image = volume.GetImageData()
        if not image or len(size) != 3 or size[2] < 2 or size != image.GetDimensions():
            return False

        # Compare the reversed file grid in local RAS to the current scene grid.
        # A crop, resample or changed orientation must keep the scene's geometry.
        direction, spacing, origin = reader.GetDirection(), reader.GetSpacing(), reader.GetOrigin()
        for row, sign in enumerate((-1, -1, 1)):  # LPS to RAS
            i, j, k = (sign * direction[3 * row + axis] * spacing[axis] for axis in range(3))
            expected = (i, j, -k, sign * origin[row] + (size[2] - 1) * k)
            for col, value in enumerate(expected):
                if not math.isclose(
                    current.GetElement(row, col), value, rel_tol=1e-6, abs_tol=1e-5
                ):
                    return False
        return True

    def exportVolume(
        self,
        volume_node: slicer.vtkMRMLScalarVolumeNode,
        path: Path,
        *,
        reverse_slices: bool = False,
    ) -> None:
        """Write a local NIfTI volume or one PNG frame with Slicer's writer.

        Write local coordinates without applying the parent transform. Restore file
        order on a detached copy so voxel edits survive and the scene stays unchanged.
        """
        if path.suffix == ".png":
            frame = slicer.util.arrayFromVolume(volume_node)
            if frame.shape[0] != 1 or (frame.ndim == 4 and frame.shape[3] != 3):
                raise MedMLXError("Choose a single grayscale or RGB image for this model.")
            if str(frame.dtype) not in ("uint8", "uint16"):
                raise MedMLXError(
                    "This model needs unsigned 8-bit or 16-bit pixels. "
                    "Convert the image with Cast Scalar Volume."
                )
        if reverse_slices:
            import vtk

            copy = slicer.vtkMRMLScalarVolumeNode()
            copy.CopyContent(volume_node, True)
            matrix = vtk.vtkMatrix4x4()
            copy.GetIJKToRASMatrix(matrix)
            copy.ReverseSliceOrder(copy.GetImageData(), matrix)
            copy.SetIJKToRASMatrix(matrix)
            writer = slicer.vtkMRMLVolumeArchetypeStorageNode()
            writer.SetFileName(str(path))
            writer.SetUseCompression(False)
            written = writer.WriteData(copy)
        else:
            written = slicer.util.exportNode(volume_node, str(path))
        if not written or not path.is_file():
            raise MedMLXError(f"Slicer could not write {volume_node.GetName()} to {path}")

    def importMask(
        self,
        mask_path: Path,
        labels: dict[int, LabelInfo],
        reference_volume: slicer.vtkMRMLScalarVolumeNode,
        target: slicer.vtkMRMLSegmentationNode | None,
        name: str,
    ) -> slicer.vtkMRMLSegmentationNode:
        """Load the mask with Slicer's volume reader and import it as segments.

        Segment names and colors come from a color table on the label map, which
        ImportLabelmapToSegmentationNode reads. A new segmentation takes the input
        volume's grid and parent transform, so the mask lands exactly on the volume.
        """
        try:
            labelmap = slicer.util.loadLabelVolume(str(mask_path), {"show": False})
        except RuntimeError as error:
            raise MedMLXError(str(error)) from error
        table = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLColorTableNode", "MedMLXLabels")
        try:
            if mask_path.suffix.lower() == ".png":
                # PNG carries no patient coordinates. Only a source-sized mask
                # can inherit the input's local spacing, direction and origin.
                shape = slicer.util.arrayFromVolume(reference_volume).shape[:3]
                if shape[0] != 1 or slicer.util.arrayFromVolume(labelmap).shape != shape:
                    raise MedMLXError("The mask dimensions do not match the input image.")
                labelmap.CopyOrientation(reference_volume)
            # Export writes local coordinates. Slicer converts from the label map's
            # parent to the destination's parent during import, including on append.
            labelmap.SetAndObserveTransformNodeID(reference_volume.GetTransformNodeID())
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
                segmentation.SetAndObserveTransformNodeID(reference_volume.GetTransformNodeID())
                segmentation.SetReferenceImageGeometryParameterFromVolumeNode(reference_volume)
            if not slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(
                labelmap, segmentation
            ):
                if target is None:
                    slicer.mrmlScene.RemoveNode(segmentation)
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


class MedMLXWidget(_slm.ScriptedLoadableModuleWidget):
    """Panel: install MedMLX once, then pick a model and volumes and import the mask."""

    def __init__(self, parent: qt.QWidget | None = None) -> None:
        _slm.ScriptedLoadableModuleWidget.__init__(self, parent)
        self.logic = MedMLXLogic()
        self.home = default_home()
        self.server = shared_server(self.home)
        self._calls: queue.Queue[Callable[[], None]] = queue.Queue()
        self._timer: qt.QTimer | None = None
        self._cancel = threading.Event()
        self._disposed = False
        self._busy = ""  # "", "check", "install", "update", "uninstall", "run"
        self._serverGeneration = self.server.generation
        self._models: list[ModelInfo] = []
        self._details: dict[str, ModelDetails] = {}
        self._inputWidgets: dict[str, slicer.qMRMLNodeComboBox] = {}
        self._paramWidgets: dict[str, qt.QLineEdit] = {}
        self._runDir: Path | None = None
        self._runVolume: slicer.vtkMRMLScalarVolumeNode | None = None
        self._runTarget: slicer.vtkMRMLSegmentationNode | None = None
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

        self._timer = qt.QTimer(self.parent)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._tick)
        self._timer.start()
        slicer.app.aboutToQuit.connect(self.server.stop)
        self._showState("checking")
        if not slicer.app.testingEnabled():  # the tests only build the panel
            self._check()

    def enter(self) -> None:
        """Refresh when the MedMLX Radiomics panel changed the shared install or server."""
        if slicer.app.testingEnabled() or self._busy:
            return
        if self.server.generation != self._serverGeneration:
            self._showState("checking")
            self._check()

    def _buildHeader(self) -> qt.QHBoxLayout:
        row = qt.QHBoxLayout()
        row.setSpacing(10)
        icon = qt.QLabel()
        pixmap = qt.QPixmap(self.resourcePath("Icons/MedMLX.png"))
        dpr = max(float(slicer.app.devicePixelRatio()), 1.0)
        pixels = round(40 * dpr)
        scaled = pixmap.scaled(pixels, pixels, qt.Qt.KeepAspectRatio, qt.Qt.SmoothTransformation)
        scaled.setDevicePixelRatio(dpr)
        icon.setPixmap(scaled)
        row.addWidget(icon)
        title = qt.QLabel(
            '<span style="font-size:17pt; font-weight:700;">'
            f'<span style="color:{_ACTION};">Med</span>MLX</span>'
        )
        title.setTextFormat(qt.Qt.RichText)
        row.addWidget(title)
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
            f"Setup downloads about {INSTALL_DOWNLOAD_GB} GB and leaves Slicer unchanged. "
            "Most models download the first time you run them."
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
        self.showAllCheck.toolTip = "Also list replaced and animal models"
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
        self.optionsEdit.setPlaceholderText(_OPTIONS_PLACEHOLDER)
        self.optionsEdit.setClearButtonEnabled(True)
        self.optionsEdit.editingFinished.connect(self._syncMirroring)
        self.optionsEdit.toolTip = _OPTIONS_TOOLTIP
        outputForm.addRow(self._formLabel("Options"), self.optionsEdit)
        body.addLayout(outputForm)

        self.mirroringRow = qt.QWidget()
        mirroringLayout = qt.QHBoxLayout(self.mirroringRow)
        mirroringLayout.setContentsMargins(_LABEL_WIDTH + 10, 0, 0, 0)
        self.mirroringCheck = qt.QCheckBox("Use mirroring (slower)")
        self.mirroringCheck.toolTip = (
            "Average predictions on flipped copies of the scan. This can change the mask."
        )
        mirroringLayout.addWidget(self.mirroringCheck)
        self.mirroringRow.setVisible(False)
        body.addWidget(self.mirroringRow)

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
        self.logButton.toolTip = "Open the log folder"
        self.logButton.clicked.connect(self.onOpenLogs)
        self.restartButton = qt.QPushButton("Restart")
        self.restartButton.clicked.connect(self.onRestart)
        self.uninstallButton = qt.QPushButton("Uninstall")
        self.uninstallButton.clicked.connect(self.onUninstall)
        for button in (self.updateButton, self.logButton, self.restartButton, self.uninstallButton):
            buttons.addWidget(button)
        column.addLayout(buttons)
        return box

    def cleanup(self) -> None:
        """Stop work started by this panel. The server stops when Slicer quits."""
        self._disposed = True
        self._cancel.set()
        if self._timer is not None:
            self._timer.stop()
        if self._busy != "run":
            self._removeRunDir()

    # ------------------------------------------------------------------ worker plumbing

    def _post(self, call: Callable[[], None]) -> None:
        """Queue ``call`` for the main thread; worker threads never touch Qt or MRML."""
        if not self._disposed:
            self._calls.put(call)

    def _work(self, kind: str, task: Callable[[], None]) -> None:
        self._busy = kind
        self._cancel = threading.Event()

        def finish_failure(summary: str, detail: str, *, cancelled: bool = False) -> None:
            alive = False
            version: str | None = None
            executable: Path | None = None
            if kind == "uninstall":
                try:
                    version = installed_version(self.home)
                except MedMLXError:
                    version = None
                executable = find_medmlx(self.home)
            elif kind not in ("install", "update") or not cancelled:
                alive = self.server.alive()
            self._post(
                lambda: self._failed(
                    kind,
                    summary,
                    detail,
                    cancelled=cancelled,
                    server_alive=alive,
                    uninstall_version=version,
                    uninstall_executable=executable,
                )
            )

        def body() -> None:
            try:
                task()
            except MedMLXCancelledError:
                finish_failure("Cancelled.", "", cancelled=True)
            except MedMLXError as error:
                text = str(error)
                finish_failure(text.splitlines()[0], text)
            except Exception:  # shown to the user with the traceback, never swallowed
                detail = traceback.format_exc()
                finish_failure("Something went wrong.", detail)

        threading.Thread(target=body, daemon=True).start()

    def _tick(self) -> None:
        while True:
            try:
                call = self._calls.get_nowait()
            except queue.Empty:
                break
            call()
        if self._busy == "run" and self._runStarted and not self._cancel.is_set():
            self._showRunText()

    # ------------------------------------------------------------------ states

    def _showState(self, state: str, detail: str = "") -> None:
        """Show one of the states in ``pills`` and enable the controls that work in it."""
        pills = {
            "checking": ("busy", "Checking"),
            "unsupported": ("error", "Not supported"),
            "absent": ("off", "Not installed"),
            "installing": ("busy", "Installing"),
            "updating": ("busy", "Updating"),
            "removing": ("busy", "Removing"),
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
        self.installCancel.setEnabled(installing)
        for label in self.stepLabels:
            label.setVisible(installing)
        if state == "unsupported":
            self.setupText.setText(detail)
        # An update shows its progress and Cancel button in the run card.
        self.runCard.setEnabled(state in ("ready", "running", "updating"))
        self.runCard.setVisible(installed or state in ("starting", "checking"))
        idle = state in ("ready", "error")
        for button in (self.updateButton, self.uninstallButton):
            button.setEnabled(idle and self._version is not None)
        can_start = (
            self.server.owned or self._version is not None or find_medmlx(self.home) is not None
        )
        external = state != "error" and not self.server.owned and bool(self._models)
        self.restartButton.setEnabled(idle and can_start and not external)
        self.restartButton.toolTip = (
            "This server was started outside Slicer. Stop or restart it there."
            if external
            else "Restart the MedMLX server"
        )
        self.advancedBox.setVisible(installed or (state == "error" and can_start))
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

    def _failed(
        self,
        kind: str,
        summary: str,
        detail: str,
        *,
        cancelled: bool = False,
        server_alive: bool = False,
        uninstall_version: str | None = None,
        uninstall_executable: Path | None = None,
    ) -> None:
        self._busy = ""
        self._runStarted = 0.0
        self._serverGeneration = self.server.generation
        if kind == "run":
            self._removeRunDir()
            self._setRunning(False)
            self.runStatus.setText(
                f'<span style="color:{_muted()}">Cancelled.</span>' if cancelled else ""
            )
            self._showState("ready" if server_alive else "error")
        elif kind in ("install", "update") and cancelled:
            # Cancel can arrive after the files are in place, or with the server stopped.
            self._setRunning(False)
            self.runStatus.setText("")
            self.installButton.setText("Install MedMLX")
            self._showState("checking")
            self._check()
        elif kind == "install":
            self._showState("error")
            for label in self.stepLabels:
                label.setVisible(True)
            self._setInstallSteps(self._installStep, failed=True)
            self.installButton.setText("Try again")
        elif kind == "uninstall":
            self._models = []
            self._details.clear()
            self._version = uninstall_version
            self.server.executable = uninstall_executable
            self.modelCombo.clear()
            self._showState("error" if self._version else "absent")
        else:
            self._setRunning(False)
            self.runStatus.setText("")
            self._showState("ready" if self._models and server_alive else "error")
        self.updateButton.setText("Check for updates")
        if not cancelled:
            self._showError(summary, detail)

    def _refreshInstallInfo(self) -> None:
        muted = _muted()
        lines: list[str] = []
        if self._version:
            lines.append(f"<b>MedMLX {self._version}</b>")
        if self.server.executable is not None and self.server.executable != self.home.medmlx:
            lines.append(f'<span style="color:{muted}">Using {self.server.executable}</span>')
        if self._models and not self.server.owned:
            lines.append(
                f'<span style="color:{muted}">Using a server started outside Slicer '
                f"(127.0.0.1:{self.server.port})</span>"
            )
        if self._version:
            lines.append(f'<span style="color:{muted}">{_tilde_path(self.home.root)}</span>')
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
        self._serverGeneration = self.server.generation
        self._version = None
        self._models = []
        self._showState("absent")

    def _starting(self, version: str | None) -> None:
        self._version = version
        self._showState("starting")
        self.runStatus.setText(f'<span style="color:{_muted()}">Starting MedMLX…</span>')

    def _ready(self, models: list[ModelInfo]) -> None:
        self._busy = ""
        self._serverGeneration = self.server.generation
        self._models = models
        self._details.clear()
        self.showAllCheck.setVisible(any(m.superseded_by or m.species != "human" for m in models))
        self._clearError()
        self._setRunning(False)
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
            with self.server.maintenance_scope():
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
        """List current human models, default first, then (with All) superseded and animal ones."""
        previous = self._selectedModelId() or self._settings.value(
            f"{_SETTINGS}/model", DEFAULT_MODEL
        )
        current: list[ModelInfo] = []
        others: list[ModelInfo] = []
        for model in sorted(self._models, key=lambda m: (m.id != DEFAULT_MODEL, m.label.lower())):
            hidden = model.superseded_by or model.species != "human"
            (others if hidden else current).append(model)
        self.modelCombo.blockSignals(True)
        self.modelCombo.clear()
        for group in (current, others if self.showAllCheck.isChecked() else []):
            if group and self.modelCombo.count:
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
        self.mirroringRow.setVisible(False)
        self.mirroringCheck.setChecked(False)
        model_id = self._selectedModelId()
        if not model_id:
            return
        self._settings.setValue(f"{_SETTINGS}/model", model_id)
        details = self._details.get(model_id)
        if details is not None:
            self._showModel(details)
            return
        self.runButton.setEnabled(False)
        self.modelInfo.setText(f'<span style="color:{_muted()}">Loading…</span>')
        endpoint = self.server.endpoint

        def work() -> None:
            try:
                details = McpHttpClient(endpoint).describe(model_id)
            except MedMLXError as error:
                text = str(error)
                self._post(lambda: self._describeFailed(model_id, text))
                return
            self._post(lambda: self._describeDone(details))

        threading.Thread(target=work, daemon=True).start()

    def _describeFailed(self, model_id: str, text: str) -> None:
        if model_id == self._selectedModelId():
            self.modelInfo.setText(f'<span style="color:#ff453a">{text}</span>')

    def _describeDone(self, details: ModelDetails) -> None:
        self._details[details.id] = details
        if details.id == self._selectedModelId():
            self._showModel(details)

    def _showModel(self, details: ModelDetails) -> None:
        self.mirroringRow.setVisible(details.supports_mirroring)
        guide = _guide_for(details.id)
        muted = _muted()
        facts: list[str] = []
        modalities = sorted({s.modality for o in details.options for s in o.images if s.modality})
        if modalities:
            facts.append(" or ".join(modalities))
        elif guide.fact:
            facts.append(guide.fact)
        if details.label_count:
            if details.label_count == 1 and details.single_label:
                facts.append(details.single_label)
            else:
                facts.append(
                    f"{details.label_count} structures"
                    if details.label_count > 1
                    else "1 structure"
                )
        lines: list[str] = []
        warning = ""
        if details.peak_memory_gb:
            ram_gib = memory_bytes() / (1 << 30)
            if ram_gib and details.peak_memory_gb > 0.75 * ram_gib:
                warning = (
                    f'<span style="color:#ff9f0a">Needs ~{details.peak_memory_gb:.0f} GB memory; '
                    f"this Mac has {ram_gib:.0f} GB.</span>"
                )
            else:
                facts.append(
                    f"~{details.peak_memory_gb:.0f} GB memory"
                    if details.peak_memory_gb >= 1
                    else "<1 GB memory"
                )
        if facts:
            lines.append(f'<span style="color:{muted}">{" · ".join(facts)}</span>')
        if guide.note and not (details.id == "mrsegmentator" and _MRSEGMENTATOR_DIR.is_dir()):
            lines.append(f'<span style="color:{muted}">{guide.note}</span>')
        listed = next((m for m in self._models if m.id == details.id), None)
        if listed is not None:
            cautions: list[str] = []
            if listed.superseded_by:
                replacement = next(
                    (m.label for m in self._models if m.id == listed.superseded_by),
                    listed.superseded_by,
                )
                cautions.append(f"Replaced by {replacement}.")
            if listed.species != "human":
                cautions.append(f"Trained on {listed.species} scans.")
            if cautions:
                lines.append(f'<span style="color:#ff9f0a">{" ".join(cautions)}</span>')
        if warning:
            lines.append(warning)
        self.modelInfo.setText("<br>".join(lines))
        self.modelInfo.toolTip = details.summary.rstrip(".") + "." if details.summary else ""
        self.optionsEdit.setPlaceholderText(guide.placeholder)
        self.optionsEdit.toolTip = guide.tooltip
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
                self._formLabel(""), qt.QLabel("This model cannot run from Slicer.")
            )
        else:
            for slot in option.images:
                selector = slicer.qMRMLNodeComboBox()
                selector.nodeTypes = ["vtkMRMLScalarVolumeNode"]
                if details.uses_pixels:
                    selector.nodeTypes = ["vtkMRMLScalarVolumeNode", "vtkMRMLVectorVolumeNode"]
                selector.noneEnabled = len(option.images) > 1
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
            edit.setPlaceholderText("Required")
            edit.toolTip = parameter.description
            self.inputsForm.addRow(self._formLabel(parameter.title), edit)
            self._paramWidgets[parameter.name] = edit
        self.runButton.setText("Run")
        self.runButton.setEnabled(option is not None)

    def _guessVolume(self, title: str, alone: bool) -> slicer.vtkMRMLNode | None:
        """The volume shown in the red view for a single input; a name match for sequences."""
        if alone:
            composite = slicer.mrmlScene.GetSingletonNode("Red", "vtkMRMLSliceCompositeNode")
            node_id = composite.GetBackgroundVolumeID() if composite else None
            return slicer.mrmlScene.GetNodeByID(node_id) if node_id else None
        # Ambiguous acquisitions require an explicit choice.
        matches = [
            node
            for node in slicer.util.getNodesByClass("vtkMRMLScalarVolumeNode")
            if matches_acquisition(node.GetName(), title)
        ]
        return matches[0] if len(matches) == 1 else None

    # ------------------------------------------------------------------ run

    def _syncMirroring(self) -> None:
        """Move a legacy JSON flag to the checkbox so later clicks take effect."""
        details = self._details.get(self._selectedModelId())
        if not details or not details.supports_mirroring:
            return
        try:
            options = parse_extra_arguments(self.optionsEdit.text)
        except ValueError:
            return  # The Run handler reports malformed options.
        value = options.pop("use_mirroring", None)
        if isinstance(value, bool):
            self.mirroringCheck.setChecked(value)
            self.optionsEdit.setText(json.dumps(options) if options else "")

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
            if node in volumes.values():
                self._showError(f"Choose a different volume for {slot.title}.", "")
                return
            volumes[slot.key] = node
        # Export writes local coordinates, so different parents would misalign the channels.
        if len({node.GetTransformNodeID() or "" for node in volumes.values()}) > 1:
            self._showError(
                "The input volumes have different parent transforms. Harden the transform on "
                "each volume in the Transforms module, then run again.",
                "",
            )
            return
        parameters: dict[str, object] = {}
        for name, edit in self._paramWidgets.items():
            if not edit.text.strip():
                self._showError(f"Enter a value for {name.replace('_', ' ')}.", "")
                return
            parameters[name] = parse_text_value(edit.text)
        self._syncMirroring()
        try:
            extra = {
                **_guide_for(details.id).arguments,
                **details.run_options(
                    self.optionsEdit.text, mirroring=self.mirroringCheck.isChecked()
                ),
            }
            if details.id == "mrsegmentator" and "weights_path" not in extra:
                if not _MRSEGMENTATOR_DIR.is_dir():
                    raise ValueError(
                        "MRSegmentator weights are not in ~/.cache/medmlx/mrsegmentator/1.2-base. "
                        "Set weights_path in Options."
                    )
                extra["weights_path"] = str(_MRSEGMENTATOR_DIR)
        except ValueError as error:
            self._showError(str(error), "")
            return
        self._clearError()

        # Include Slicer's volume export and mask import in the elapsed time.
        started = time.monotonic()
        run_dir: Path | None = None
        images: dict[str, str] = {}
        try:
            run_dir = Path(tempfile.mkdtemp(prefix="medmlx-", dir=slicer.app.temporaryPath))
            # Export runs on Slicer's UI thread. The worker reads these local
            # files once, so gzip would block the interface for no benefit.
            suffix = ".png" if details.uses_pixels else ".nii"
            # nnU-Net predictions depend on slice order, and MRSegmentator is an nnU-Net.
            # Keep all channels together.
            is_nnunet = details.id in ("nnunet", "mrsegmentator") or details.id.startswith(
                "nnunet-"
            )
            reverse_slices = is_nnunet and all(
                self.logic.sourceSlicesReversed(node) for node in volumes.values()
            )
            for key, node in volumes.items():
                path = run_dir / f"{key.replace('.', '_')}{suffix}"
                self.logic.exportVolume(node, path, reverse_slices=reverse_slices)
                images[key] = str(path)
            arguments = build_run_arguments(
                option, images, str(run_dir / "output"), parameters, extra
            )
        except Exception as error:  # shown to the user; nothing is running yet
            if run_dir is not None:
                shutil.rmtree(run_dir, ignore_errors=True)
            if isinstance(error, MedMLXError):
                self._showError(str(error), "")
            else:
                self._showError("The input could not be prepared.", traceback.format_exc())
            return

        self._runDir = run_dir
        self._runVolume = next(iter(volumes.values()))
        self._runTarget = cast(
            "slicer.vtkMRMLSegmentationNode | None", self.outputSelector.currentNode()
        )
        self._runModel = details
        self._runStarted = started
        self._setRunning(True)
        self._showState("running")

        def status(text: str, fraction: float | None) -> None:
            self._post(lambda: self._runProgress(text, fraction))

        def task() -> None:
            try:
                with self.server.run_scope():
                    self.server.connect_or_start(
                        self.server.executable or find_medmlx(self.home), self._cancel
                    )
                    result = run_model(
                        self.server.endpoint, details.id, arguments, self._cancel, status
                    )
                self._post(lambda: self._finish(result))
            finally:
                if self._disposed:
                    shutil.rmtree(run_dir, ignore_errors=True)

        self._work("run", task)

    def _setRunning(self, running: bool) -> None:
        self.runButton.setVisible(not running)
        self.runCancel.setVisible(running)
        self.runCancel.setEnabled(running)
        self.runProgress.setVisible(running)
        self.runProgress.setRange(0, 0)
        for control in (
            self.modelCombo,
            self.showAllCheck,
            self.optionCombo,
            *self._inputWidgets.values(),
            *self._paramWidgets.values(),
            self.outputSelector,
            self.optionsEdit,
            self.mirroringCheck,
        ):
            control.setEnabled(not running)
        self.show3DButton.setVisible(False)
        if running:
            self._runText = ""

    def _runProgress(self, text: str, fraction: float | None) -> None:
        if self._busy != "run" or self._cancel.is_set():
            return
        # Some runners repeat the cache hit throughout inference.
        if text.startswith("Using cached weights for "):
            text, fraction = "Running", None
        self._runText = text
        self._showRunText()
        if fraction is None:
            self.runProgress.setRange(0, 0)
        else:
            self.runProgress.setRange(0, 1000)
            self.runProgress.setValue(int(fraction * 1000))

    def _showRunText(self) -> None:
        elapsed = _format_seconds(time.monotonic() - self._runStarted)
        text = {"": "Starting", "Running": "Running"}.get(self._runText, self._runText)
        self.runStatus.setText(f'{text} <span style="color:{_muted()}">· {elapsed}</span>')

    def onCancel(self) -> None:
        """Cancel the install or run in progress."""
        self._cancel.set()
        self.runCancel.setEnabled(False)
        self.installCancel.setEnabled(False)
        self.runStatus.setText(f'<span style="color:{_muted()}">Cancelling…</span>')
        self.installStatus.setText("Cancelling…")

    def _removeRunDir(self) -> None:
        self._runVolume = None
        self._runTarget = None
        if self._runDir is not None:
            shutil.rmtree(self._runDir, ignore_errors=True)
            self._runDir = None

    def _finish(self, result: JobResult) -> None:
        if self._cancel.is_set():
            self._failed("run", "Cancelled.", "", cancelled=True)
            return
        self._busy = ""
        started = self._runStarted
        self._runStarted = 0.0
        details = self._runModel
        try:
            volume, target = self._runVolume, self._runTarget
            if volume is None or not slicer.mrmlScene.IsNodePresent(volume):
                raise MedMLXError("The input volume was removed while the model was running.")
            if target is not None and not slicer.mrmlScene.IsNodePresent(target):
                raise MedMLXError("The output segmentation was removed during the run.")
            previous_count = target.GetSegmentation().GetNumberOfSegments() if target else 0
            role, mask_path = select_mask(result)
            name = f"{volume.GetName()} {details.label if details else 'MedMLX'}"
            segmentation = self.logic.importMask(
                Path(mask_path),
                label_infos(result, role),
                volume,
                target,
                name,
            )
        except Exception as error:  # shown to the user; the panel must not stay in "running"
            if isinstance(error, MedMLXError):
                detail = str(error)
                summary = detail.splitlines()[0]
            else:
                summary = "The mask could not be imported."
                detail = traceback.format_exc()
            self._setRunning(False)
            self.runStatus.setText("")
            self._showState("ready")
            self._showError(summary, detail)
            return
        finally:
            self._removeRunDir()
        self._lastSegmentation = segmentation
        self._setRunning(False)
        self._showState("ready")
        seconds = time.monotonic() - started
        count = segmentation.GetSegmentation().GetNumberOfSegments() - previous_count
        note = ""
        if self.mirroringCheck.isChecked() and result.mirroring_used is False:
            note = "<br>These weights do not use mirroring."
        if not count:
            if target is None:
                slicer.mrmlScene.RemoveNode(segmentation)
            self._lastSegmentation = None
            self.runStatus.setText(f"No structures found ({_format_seconds(seconds)}).{note}")
            return
        noun = "segment" if count == 1 else "segments"
        self.runStatus.setText(
            f'<span style="color:#34c759">\u2713</span>&nbsp; {count} {noun}'
            f" in {_format_seconds(seconds)}{note}"
        )
        self.show3DButton.setVisible(True)
        slicer.util.setSliceViewerLayers(background=volume, fit=False)

    def onShow3D(self) -> None:
        """Build closed surfaces for the last result and center the 3D view on them."""
        segmentation = self._lastSegmentation
        if segmentation is None or not slicer.mrmlScene.IsNodePresent(segmentation):
            self.show3DButton.setVisible(False)
            return
        slicer.app.setOverrideCursor(qt.QCursor(qt.Qt.WaitCursor))
        try:
            segmentation.CreateClosedSurfaceRepresentation()
        finally:
            slicer.app.restoreOverrideCursor()
        layout = slicer.app.layoutManager()
        if layout and layout.threeDViewCount:
            layout.threeDWidget(0).threeDView().resetFocalPoint()

    # ------------------------------------------------------------------ install management

    def onUpdate(self) -> None:
        """Check PyPI for a newer MedMLX and update the private install on request."""
        if self._busy:
            return
        current = self._version or ""
        self._clearError()
        self.updateButton.setText("Checking…")
        self.updateButton.setEnabled(False)

        def task() -> None:
            latest = latest_version()
            external = not self.server.owned and self.server.alive()
            self._post(lambda: self._offerUpdate(current, latest, external))

        self._work("update", task)

    def _offerUpdate(self, current: str, latest: str, external: bool) -> None:
        self._busy = ""
        self.updateButton.setText("Check for updates")
        self.updateButton.setEnabled(True)
        if version_key(latest) <= version_key(current):
            slicer.util.infoDisplay(f"MedMLX {current} is up to date.", windowTitle="MedMLX")
            return
        if external:
            slicer.util.infoDisplay(
                f"MedMLX {latest} is available. Stop the server you started outside Slicer, "
                "then check again.",
                windowTitle="MedMLX",
            )
            return
        if not slicer.util.confirmOkCancelDisplay(
            f"Update MedMLX {current} to {latest}? Runs stop while it updates.",
            windowTitle="MedMLX",
        ):
            return
        self._setRunning(True)
        self._showState("updating")
        installer = Installer(self.home, threading.Event())

        def progress(text: str, _fraction: float | None) -> None:
            self._post(lambda: self._showUpdateText(text))

        def task() -> None:
            with self.server.maintenance_scope():
                installer.cancel = self._cancel
                self.server.stop()
                version = installer.upgrade(progress)
                self._post(lambda: self._updated(version))
                self.server.connect_or_start(self.home.medmlx, self._cancel)
                models = McpHttpClient(self.server.endpoint).list_models()
                self._post(lambda: self._ready(models))

        self._work("update", task)
        self._showUpdateText("Stopping the server")

    def _showUpdateText(self, text: str) -> None:
        if not self._cancel.is_set():
            self.runStatus.setText(f'<span style="color:{_muted()}">{text}…</span>')

    def _updated(self, version: str) -> None:
        self._version = version
        self._showState("updating")
        self._showUpdateText(f"Starting MedMLX {version}")

    def onRestart(self) -> None:
        """Stop and start the server this panel owns."""
        if self._busy:
            return
        self._clearError()
        self._showState("starting")
        self.runStatus.setText(f'<span style="color:{_muted()}">Restarting MedMLX…</span>')

        def task() -> None:
            with self.server.maintenance_scope():
                self.server.stop()
                executable = self.server.executable or find_medmlx(self.home)
                self.server.connect_or_start(executable, self._cancel)
                models = McpHttpClient(self.server.endpoint).list_models()
                self._post(lambda: self._ready(models))

        self._work("check", task)

    def onOpenLogs(self) -> None:
        self.home.logs.mkdir(parents=True, exist_ok=True)
        qt.QDesktopServices.openUrl(qt.QUrl.fromLocalFile(str(self.home.logs)))

    def onUninstall(self) -> None:
        """Remove the private install after confirmation; model weights stay cached."""
        if self._busy:
            return
        if not self.server.owned and self.server.alive():
            slicer.util.infoDisplay(
                "The running MedMLX server was started outside Slicer. "
                "Stop that server, then uninstall again.",
                windowTitle="MedMLX",
            )
            return
        if not slicer.util.confirmOkCancelDisplay(
            "Uninstall MedMLX?\n\nDownloaded model weights stay in ~/.cache.",
            windowTitle="Uninstall MedMLX",
        ):
            return
        self._clearError()
        self._showState("removing")

        def task() -> None:
            with self.server.maintenance_scope():
                self.server.stop()
                Installer(self.home, self._cancel).uninstall()
                self._post(self._uninstalled)

        self._work("uninstall", task)

    def _uninstalled(self) -> None:
        self._models = []
        self._details.clear()
        self._version = None
        self.server.executable = None
        self.modelCombo.clear()
        self._showState("checking")
        self._check()


class MedMLXTest(_slm.ScriptedLoadableModuleTest):
    """Round-trip test of the geometry path; needs no MedMLX server."""

    def setUp(self) -> None:
        slicer.mrmlScene.Clear(0)

    def runTest(self) -> None:
        """Reload and Test calls this alone; unittest calls ``setUp`` and the test itself."""
        self.setUp()
        self.test_MedMLX1()

    def test_MedMLX1(self) -> None:
        """Round-trip a rotated, anisotropic volume under a parent transform."""
        import numpy as np
        import SimpleITK as sitk
        import vtk

        logic = MedMLXLogic()
        array = np.zeros((6, 8, 10), dtype=np.uint8)  # K, J, I
        array[1:3, 2:5, 3:9] = 2
        volume = slicer.util.addVolumeFromArray(array)
        volume.SetSpacing(1.5, 0.8, 2.5)
        volume.SetOrigin(-10.0, 25.0, 7.0)
        volume.SetIJKToRASDirections(0, -1, 0, 1, 0, 0, 0, 0, 1)

        # A translation larger than the field of view exposes a lost parent transform.
        transform = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLinearTransformNode")
        matrix = vtk.vtkMatrix4x4()
        matrix.SetElement(0, 3, 37.0)
        transform.SetMatrixTransformToParent(matrix)
        volume.SetAndObserveTransformNodeID(transform.GetID())

        with tempfile.TemporaryDirectory(prefix="medmlx-test-") as scratch:
            path = Path(scratch) / "mask.nii"
            logic.exportVolume(volume, path)
            labels = {2: LabelInfo(2, "test_structure", color_for_label(2))}
            # A left-handed source loads in reverse K order. Edits in Slicer
            # must survive restoring file order and reimporting the mask.
            source = Path(scratch) / "reversed.nii"
            logic.exportVolume(volume, source, reverse_slices=True)
            loaded = slicer.util.loadVolume(str(source), {"show": False})
            self.assertTrue(logic.sourceSlicesReversed(loaded))
            loaded.SetAndObserveTransformNodeID(transform.GetID())
            edited = slicer.util.arrayFromVolume(loaded)
            edited[0, 0, 0] = 2
            expected = np.array(edited, dtype=np.uint8, copy=True)
            restored = Path(scratch) / "restored.nii"
            logic.exportVolume(loaded, restored, reverse_slices=True)
            self.assertTrue(bool((edited == expected).all()))
            image = sitk.ReadImage(str(restored))
            self.assertEqual(image.GetPixel((0, 0, 5)), 2)
            self.assertEqual(image.GetPixel((0, 0, 0)), 0)
            self.assertEqual(image.GetOrigin(), (10.0, -25.0, 19.5))
            self.assertEqual(image.GetDirection()[-1], -1.0)
            result = logic.importMask(restored, labels, loaded, None, "MedMLXSliceTest")
            first_id = result.GetSegmentation().GetNthSegmentID(0)
            actual = slicer.util.arrayFromSegmentBinaryLabelmap(result, first_id, loaded)
            self.assertTrue(bool((actual.astype(bool) == (expected == 2)).all()))
            loaded.SetOrigin(100.0, 0.0, 0.0)
            self.assertTrue(not logic.sourceSlicesReversed(loaded))
            # An existing target outside the volume's transform needs a coordinate
            # conversion. A new target inherits the transform and needs none.
            existing = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode")
            for target in (None, existing):
                segmentation = logic.importMask(path, labels, volume, target, "MedMLXTest")
                if target is not None:
                    self.assertEqual(segmentation, target)
                segments = segmentation.GetSegmentation()
                self.assertEqual(segments.GetNumberOfSegments(), 1)
                segment_id = segments.GetNthSegmentID(0)
                self.assertEqual(segments.GetSegment(segment_id).GetName(), "test_structure")
                mask = slicer.util.arrayFromSegmentBinaryLabelmap(segmentation, segment_id, volume)
                self.assertTrue(bool((mask.astype(bool) == (array == 2)).all()))
            # PNG has no spatial metadata. Check the pixel order and the
            # reference volume's geometry independently of the file reader.
            frame = slicer.util.addVolumeFromArray(array[1:2])
            frame.SetSpacing(0.7, 1.25, 2.0)
            frame.SetOrigin(-37.0, 15.0, 18.0)
            frame.SetIJKToRASDirections(0, -1, 0, 1, 0, 0, 0, 0, 1)
            frame.SetAndObserveTransformNodeID(transform.GetID())
            png = Path(scratch) / "mask.png"
            logic.exportVolume(frame, png)
            segmentation = logic.importMask(png, labels, frame, None, "MedMLXFrameTest")
            segment_id = segmentation.GetSegmentation().GetNthSegmentID(0)
            mask = slicer.util.arrayFromSegmentBinaryLabelmap(segmentation, segment_id, frame)
            self.assertTrue(bool((mask.astype(bool) == (array[1:2] == 2)).all()))
        self.delayDisplay("MedMLX geometry round trip passed")
