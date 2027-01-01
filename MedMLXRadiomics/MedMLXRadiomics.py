"""3D Slicer module that measures radiomics features of segments with MedMLX."""

from __future__ import annotations

import html
import math
import queue
import shutil
import tempfile
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

import ctk
import qt
import slicer

# Import the module, not its classes: unittest would also collect an imported test base class.
import slicer.ScriptedLoadableModule as _slm

from MedMLXLib.client import (
    McpHttpClient,
    MedMLXCancelledError,
    MedMLXError,
    parse_extra_arguments,
)
from MedMLXLib.install import (
    INSTALL_STEPS,
    Installer,
    default_home,
    find_medmlx,
    free_disk_bytes,
    installed_version,
    latest_version,
    platform_problem,
    version_key,
)
from MedMLXLib.radiomics import (
    DEFAULT_FEATURE_CLASSES,
    FEATURE_FAMILY_LABELS,
    IMAGE_TYPES,
    RADIOMICS_MODEL_ID,
    ROI_ONLY_FAMILIES,
    VOXEL_DEFAULT_FEATURES,
    RadiomicsConfig,
    RadiomicsRow,
    RadiomicsRunResult,
    SegmentMask,
    VoxelMap,
    build_radiomics_arguments,
    parse_explicit_features,
    parse_float_tuple,
    run_radiomics,
    table_columns_and_rows,
    write_radiomics_csv,
)
from MedMLXLib.server import shared_server

if TYPE_CHECKING:
    from slicer.ScriptedLoadableModule import ModuleParent

INSTALL_DOWNLOAD_GB = 1  # uv, Python, medmlx and its runtimes
INSTALL_FREE_GB = 10  # install plus room for the first model weights
_ACTION = "#ae2038"
_ACTION_HOVER = "#c32943"
_WINDOW_TITLE = "MedMLX Radiomics"
_LABEL_WIDTH = 96
_LIST_HEIGHT = 120
# A full TotalSegmentator mask has 117 segments. Larger masks start with none checked.
_AUTO_SELECT_LIMIT = 10
_MAP_COLORS = "vtkMRMLColorTableNodeFileViridis.txt"
# Label maps get one of these tables by default, so its names say nothing about the labels.
_DEFAULT_LABEL_COLORS = (
    "vtkMRMLColorTableNodeLabels",
    "vtkMRMLColorTableNodeFileGenericColors.txt",
)
_SETUP_TEXT = (
    f"Setup downloads about {INSTALL_DOWNLOAD_GB} GB and leaves Slicer unchanged. "
    "The MedMLX module uses the same install."
)
_ADD_TEXT = (
    "This MedMLX install does not include radiomics. Adding it also updates MedMLX to the "
    "latest version that works with this module."
)
_EXTERNAL_TEXT = (
    "This MedMLX was installed outside Slicer and does not include radiomics. In Terminal, run"
    '<br><code>uv tool install --python 3.13 "medmlx[segment,vision,mcp]"</code><br>'
    "then restart any MedMLX server you started and click <b>Check again</b>."
)
_YAML_TOOLTIP = "The params file sets these. Clear Params YAML to edit them here."


def _tilde_path(path: Path) -> str:
    try:
        return f"~/{path.relative_to(Path.home())}"
    except ValueError:
        return str(path)


class MedMLXRadiomics(_slm.ScriptedLoadableModule):
    """Module descriptor."""

    def __init__(self, parent: ModuleParent) -> None:
        super().__init__(parent)
        self.parent.title = "MedMLX Radiomics"
        self.parent.categories = ["Quantification"]
        self.parent.dependencies = ["MedMLX"]
        self.parent.contributors = ["Joseph Sandoval (UTMB)", "Alfredo Sandoval Jr."]
        self.parent.helpText = (
            "Extract radiomics features from segments as a table or as voxel maps. "
            'See <a href="https://medmlx.org">medmlx.org</a>.'
        )
        self.parent.acknowledgementText = (
            "Sandoval J, Sandoval A Jr, Saleem A. MedMLX: On-Device Medical Imaging AI for "
            "Apple Silicon. medRxiv. 2026. doi:10.64898/2026.10.28.26366762"
        )


class MedMLXRadiomicsLogic(_slm.ScriptedLoadableModuleLogic):
    """Slicer-side work: volume and mask export, table and voxel-map import."""

    def exportVolume(self, volume_node: slicer.vtkMRMLScalarVolumeNode, path: Path) -> None:
        """Write a NIfTI file in local coordinates, without the parent transform."""
        if not volume_node.GetImageData():
            raise MedMLXError(f"{volume_node.GetName()} has no image data.")
        writer = slicer.vtkMRMLVolumeArchetypeStorageNode()
        writer.SetFileName(str(path))
        writer.SetUseCompression(path.suffix.lower() == ".gz")
        if not writer.WriteData(volume_node) or not path.is_file():
            raise MedMLXError(f"Slicer could not write {volume_node.GetName()} to {path}")

    @staticmethod
    def volumeGeometry(
        volume_node: slicer.vtkMRMLScalarVolumeNode,
    ) -> tuple[str, tuple[float, ...]]:
        """Snapshot parent transform ID and 4x4 local IJK-to-RAS matrix."""
        import vtk

        matrix = vtk.vtkMatrix4x4()
        volume_node.GetIJKToRASMatrix(matrix)
        values = tuple(matrix.GetElement(row, col) for row in range(4) for col in range(4))
        return volume_node.GetTransformNodeID() or "", values

    @staticmethod
    def geometriesMatch(
        first: tuple[str, tuple[float, ...]], second: tuple[str, tuple[float, ...]]
    ) -> bool:
        """Whether two geometry snapshots share the same parent transform and grid."""
        return first[0] == second[0] and all(
            math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-5) for a, b in zip(first[1], second[1])
        )

    def exportSegmentationMasks(
        self,
        segmentation_node: slicer.vtkMRMLSegmentationNode,
        segment_ids: Sequence[str],
        reference_volume: slicer.vtkMRMLScalarVolumeNode,
        run_dir: Path,
    ) -> list[SegmentMask]:
        """Write one 8-bit binary mask per segment on the volume's grid, skipping empty segments.

        Separate files keep overlapping segments whole. Slicer resamples each segment from
        the segmentation's parent transform to the volume's.
        """
        import vtk

        image = reference_volume.GetImageData()
        if not image:
            raise MedMLXError(f"{reference_volume.GetName()} has no image data.")
        needed = len(segment_ids) * image.GetNumberOfPoints() + 64_000_000
        free = free_disk_bytes(run_dir)
        if free < needed:
            raise MedMLXError(
                f"Exporting {_count(len(segment_ids), 'segment')} needs about "
                f"{needed / 1e9:.1f} GB of free temporary disk space; {free / 1e9:.1f} GB is free."
            )
        masks: list[SegmentMask] = []
        for index, segment_id in enumerate(segment_ids):
            segment = segmentation_node.GetSegmentation().GetSegment(segment_id)
            if not segment:
                raise MedMLXError("A selected segment was removed. Check the segment list.")
            name = segment.GetName()
            ids = vtk.vtkStringArray()
            ids.InsertNextValue(segment_id)
            labelmap = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", "MedMLXMask")
            try:
                if not slicer.modules.segmentations.logic().ExportSegmentsToLabelmapNode(
                    segmentation_node, ids, labelmap, reference_volume
                ):
                    raise MedMLXError(f"Slicer could not export the segment {name}.")
                if not slicer.util.arrayFromVolume(labelmap).any():
                    continue
                caster = vtk.vtkImageCast()
                caster.SetInputData(labelmap.GetImageData())
                caster.SetOutputScalarTypeToUnsignedChar()
                caster.Update()
                labelmap.SetAndObserveImageData(caster.GetOutput())
                path = run_dir / f"mask_{index:03d}.nii"
                self.exportVolume(labelmap, path)
                masks.append(SegmentMask(name=name, mask_path=str(path), label=1))
            finally:
                self._removeLabelmap(labelmap)
        if not masks:
            raise MedMLXError(
                f"The selected segments have no voxels inside {reference_volume.GetName()}."
            )
        return masks

    @staticmethod
    def _removeLabelmap(labelmap: slicer.vtkMRMLLabelMapVolumeNode) -> None:
        """Remove an exported label map and the color table Slicer creates with it."""
        display = labelmap.GetDisplayNode()
        colors = display.GetColorNode() if display else None
        slicer.mrmlScene.RemoveNode(labelmap)
        if colors and colors.GetID() not in _DEFAULT_LABEL_COLORS:
            slicer.mrmlScene.RemoveNode(colors)

    def exportLabelmapMasks(
        self,
        labelmap_node: slicer.vtkMRMLLabelMapVolumeNode,
        labels: Sequence[tuple[int, str]],
        reference_volume: slicer.vtkMRMLScalarVolumeNode,
        run_dir: Path,
    ) -> list[SegmentMask]:
        """Write the label map once and return one mask per ``(value, name)`` label."""
        # Export writes local coordinates, so different parents would misalign the mask.
        if (labelmap_node.GetTransformNodeID() or "") != (
            reference_volume.GetTransformNodeID() or ""
        ):
            raise MedMLXError(
                "The volume and the label map have different parent transforms. Harden the "
                "transform on each one in the Transforms module, then run again."
            )
        path = run_dir / "mask.nii"
        self.exportVolume(labelmap_node, path)
        return [SegmentMask(name=name, mask_path=str(path), label=value) for value, name in labels]

    def labelmapEntries(
        self, labelmap_node: slicer.vtkMRMLLabelMapVolumeNode
    ) -> list[tuple[int, str]]:
        """List the positive label values in the image with their color-table names."""
        import vtk

        values = vtk.vtkIntArray()
        image = labelmap_node.GetImageData()
        if image:
            slicer.vtkSlicerSegmentationsModuleLogic.GetAllLabelValues(values, image)
        display = labelmap_node.GetDisplayNode()
        colors = display.GetColorNode() if display else None
        if colors and colors.GetID() in _DEFAULT_LABEL_COLORS:
            colors = None
        entries: list[tuple[int, str]] = []
        for index in range(values.GetNumberOfValues()):
            label = values.GetValue(index)
            if label <= 0:
                continue
            name = ""
            if colors and label < colors.GetNumberOfColors():
                name = (colors.GetColorName(label) or "").strip()
            entries.append((label, name if name not in ("", "(none)") else f"Label {label}"))
        return entries

    def importRoiTable(
        self,
        rows: Sequence[RadiomicsRow],
        target_table: slicer.vtkMRMLTableNode | None,
        name: str,
    ) -> slicer.vtkMRMLTableNode:
        """Add one table row per region, keeping the rows already in ``target_table``.

        Values stay text so that ``NaN`` and the reported precision survive.
        """
        import vtk

        columns, data = table_columns_and_rows(rows)
        table = target_table
        if table is None:
            unique = slicer.mrmlScene.GenerateUniqueName(name)  # the Output menu lists names only
            table = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLTableNode", unique)
            table.SetUseColumnTitleAsColumnHeader(True)
            table.SetLocked(True)  # measurements, not notes; the Tables module can unlock it
        # Check first, so that a refused append leaves the table unchanged.
        for column in columns:
            existing = table.GetTable().GetColumnByName(column)
            if existing and not isinstance(existing, vtk.vtkStringArray):
                raise MedMLXError(
                    f"{table.GetName()} stores {column} as numbers. Choose New table under Output."
                )
        with slicer.util.NodeModify(table):
            for column in columns:
                if table.GetColumnIndex(column) < 0:
                    # Explicitly add a string column so tables with numeric defaults keep text.
                    array = vtk.vtkStringArray()
                    array.SetName(column)
                    table.AddColumn(array)
            indexes = [table.GetColumnIndex(column) for column in columns]
            for values in data:
                row = table.AddEmptyRow()
                for index, value in zip(indexes, values):
                    table.SetCellText(row, index, value)
        return table

    def importVoxelMaps(
        self, maps: Sequence[VoxelMap], reference_volume: slicer.vtkMRMLScalarVolumeNode
    ) -> list[slicer.vtkMRMLScalarVolumeNode]:
        """Load each map as a volume under the reference volume's parent transform."""
        loaded: list[slicer.vtkMRMLScalarVolumeNode] = []
        try:
            for voxel_map in maps:
                node = slicer.util.loadVolume(voxel_map.path, {"show": False})
                loaded.append(node)
                node.SetName(
                    f"{reference_volume.GetName()} {voxel_map.segment} {voxel_map.feature}"
                )
                node.SetAndObserveTransformNodeID(reference_volume.GetTransformNodeID())
                # The run folder is deleted next. Without its file, Slicer counts the map as
                # unsaved and offers to save it with the scene.
                storage = node.GetStorageNode()
                if storage:
                    slicer.mrmlScene.RemoveNode(storage)
                display = node.GetDisplayNode()
                if display:
                    display.SetAndObserveColorNodeID(_MAP_COLORS)
        except RuntimeError as error:
            for node in loaded:
                slicer.mrmlScene.RemoveNode(node)
            raise MedMLXError(str(error)) from error
        return loaded


def _is_dark() -> bool:
    return slicer.app.palette().color(qt.QPalette.Window).lightness() < 128


def _muted() -> str:
    return "#a1a1a6" if _is_dark() else "#6e6e73"


def _format_seconds(seconds: float) -> str:
    whole = int(seconds)
    return f"{whole // 60}:{whole % 60:02d}"


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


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


class MedMLXRadiomicsWidget(_slm.ScriptedLoadableModuleWidget):
    """Panel: choose a volume, segments and features, then import a table or voxel maps."""

    def __init__(self, parent: qt.QWidget | None = None) -> None:
        _slm.ScriptedLoadableModuleWidget.__init__(self, parent)
        self.logic = MedMLXRadiomicsLogic()
        self.home = default_home()
        self.server = shared_server(self.home)
        self._calls: queue.Queue[Callable[[], None]] = queue.Queue()
        self._timer: qt.QTimer | None = None
        self._cancel = threading.Event()
        self._disposed = False
        self._busy = ""  # "", "check", "install", "update", "uninstall", "run"
        self._state = ""
        self._serverGeneration = self.server.generation
        self._sceneCloseTag: int | None = None
        self._connected = False  # a server has answered
        self._available = False  # and it lists the radiomics model
        self._version: str | None = None
        self._installStep = -1
        self._errorDetail = ""
        self._maskId = ""  # the mask whose segments are listed
        self._roiShapeChecked = True
        self._runDir: Path | None = None
        self._runVolume: slicer.vtkMRMLScalarVolumeNode | None = None
        self._runGeometry: tuple[str, tuple[float, ...]] | None = None
        self._runTarget: slicer.vtkMRMLTableNode | None = None
        self._runSkipped = 0
        self._runStarted = 0.0
        self._runText = ""
        self._lastRows: tuple[RadiomicsRow, ...] = ()
        self._lastTable: slicer.vtkMRMLTableNode | None = None
        self._lastVolume: slicer.vtkMRMLScalarVolumeNode | None = None
        self._lastMap: slicer.vtkMRMLScalarVolumeNode | None = None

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

        self._chooseInputs()
        self._onModeChanged()
        self._onMaskChanged()
        self._sceneCloseTag = slicer.mrmlScene.AddObserver(
            slicer.mrmlScene.EndCloseEvent, self._onSceneClosed
        )
        self._timer = qt.QTimer(self.parent)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._tick)
        self._timer.start()
        slicer.app.aboutToQuit.connect(self.server.stop)
        self._showState("checking")
        if not slicer.app.testingEnabled():  # the tests only build the panel
            self._check()

    def _onSceneClosed(self, *_args: object) -> None:
        """Drop references to results from a closed scene."""
        self._lastRows = ()
        self._lastTable = None
        self._lastVolume = None
        self._lastMap = None
        self._maskId = ""
        for button in (self.tableButton, self.csvButton, self.mapButton):
            button.setVisible(False)
        if not self._busy:
            self.runStatus.setText("")
        self._fillSegments()

    def enter(self) -> None:
        """Pick up segments, and an install, that changed while another module was open."""
        self._fillSegments()
        if slicer.app.testingEnabled() or self._busy:
            return
        if (
            self._state in ("absent", "needs_radiomics", "error")
            or self.server.generation != self._serverGeneration
        ):
            self._showState("checking")
            self._check()

    def _buildHeader(self) -> qt.QHBoxLayout:
        row = qt.QHBoxLayout()
        row.setSpacing(10)
        icon = qt.QLabel()
        pixmap = qt.QPixmap(self.resourcePath("Icons/MedMLXRadiomics.png"))
        dpr = max(float(slicer.app.devicePixelRatio()), 1.0)
        pixels = round(40 * dpr)
        scaled = pixmap.scaled(pixels, pixels, qt.Qt.KeepAspectRatio, qt.Qt.SmoothTransformation)
        scaled.setDevicePixelRatio(dpr)
        icon.setPixmap(scaled)
        row.addWidget(icon)
        title = qt.QLabel(
            '<span style="font-size:17pt; font-weight:700;">'
            f'<span style="color:{_ACTION};">Med</span>MLX</span>'
            '<span style="font-size:17pt;"> Radiomics</span>'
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

    def _card(self, heading: str) -> tuple[qt.QFrame, qt.QVBoxLayout, qt.QLabel]:
        card = qt.QFrame()
        card.setObjectName("medmlxCard")
        body = qt.QVBoxLayout(card)
        body.setContentsMargins(14, 12, 14, 14)
        body.setSpacing(10)
        title = qt.QLabel(heading)
        title.setStyleSheet("font-weight: 600; font-size: 13pt;")
        body.addWidget(title)
        return card, body, title

    def _buildSetupCard(self) -> qt.QFrame:
        card, body, self.setupTitle = self._card("Set up MedMLX")
        self.setupText = qt.QLabel(_SETUP_TEXT)
        self.setupText.setWordWrap(True)
        self.setupText.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
        body.addWidget(self.setupText)

        self.installButton = qt.QPushButton("Install MedMLX")
        self.installButton.setObjectName("medmlxPrimary")
        self.installButton.setCursor(qt.QCursor(qt.Qt.PointingHandCursor))
        self.installButton.clicked.connect(self.onSetup)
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

    def _form(self, parent: qt.QWidget | None = None) -> qt.QFormLayout:
        form = qt.QFormLayout(parent) if parent else qt.QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(8)
        form.setFieldGrowthPolicy(qt.QFormLayout.AllNonFixedFieldsGrow)
        return form

    @staticmethod
    def _addRow(form: qt.QFormLayout, text: str, field: qt.QWidget) -> tuple[qt.QLabel, qt.QWidget]:
        """Add a row whose label has a fixed width, so the fields of every form line up."""
        label = qt.QLabel(text)
        label.setMinimumWidth(_LABEL_WIDTH)
        form.addRow(label, field)
        return label, field

    @staticmethod
    def _showRow(row: tuple[qt.QLabel, qt.QWidget], visible: bool) -> None:
        for widget in row:
            widget.setVisible(visible)

    @staticmethod
    def _lineEdit(placeholder: str, tooltip: str) -> qt.QLineEdit:
        edit = qt.QLineEdit()
        edit.setPlaceholderText(placeholder)
        edit.setClearButtonEnabled(True)
        edit.toolTip = tooltip
        return edit

    @staticmethod
    def _checkGrid(boxes: Sequence[qt.QCheckBox]) -> qt.QWidget:
        """Lay out check boxes in two columns."""
        panel = qt.QWidget()
        grid = qt.QGridLayout(panel)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(4)
        for index, box in enumerate(boxes):
            grid.addWidget(box, index // 2, index % 2)
        return panel

    def _buildRunCard(self) -> qt.QFrame:
        card, body, _title = self._card("Extract")
        self.inputPanel = qt.QWidget()
        inputs = qt.QVBoxLayout(self.inputPanel)
        inputs.setContentsMargins(0, 0, 0, 0)
        inputs.setSpacing(10)
        body.addWidget(self.inputPanel)

        form = self._form()
        inputs.addLayout(form)
        self.volumeSelector = slicer.qMRMLNodeComboBox()
        self.volumeSelector.nodeTypes = ["vtkMRMLScalarVolumeNode"]
        self.volumeSelector.showChildNodeTypes = False  # label maps are scalar volumes too
        self.volumeSelector.noneEnabled = False
        self.volumeSelector.addEnabled = False
        self.volumeSelector.removeEnabled = False
        self.volumeSelector.toolTip = "Image to measure"
        self.volumeSelector.setMRMLScene(slicer.mrmlScene)
        self._addRow(form, "Volume", self.volumeSelector)

        self.maskSelector = slicer.qMRMLNodeComboBox()
        self.maskSelector.nodeTypes = ["vtkMRMLSegmentationNode", "vtkMRMLLabelMapVolumeNode"]
        self.maskSelector.noneEnabled = False
        self.maskSelector.addEnabled = False
        self.maskSelector.removeEnabled = False
        self.maskSelector.toolTip = "Segmentation or label map with the regions to measure"
        self.maskSelector.setMRMLScene(slicer.mrmlScene)
        self._addRow(form, "Mask", self.maskSelector)
        self.segmentLabel, _field = self._addRow(form, "Segments", self._buildSegmentList())

        self.modeCombo = qt.QComboBox()
        self.modeCombo.addItem("ROI features (table)")
        self.modeCombo.addItem("Voxel maps (volumes)")
        self.modeCombo.toolTip = (
            "ROI features give one value per segment. Voxel maps give one volume per feature."
        )
        self._addRow(form, "Mode", self.modeCombo)

        inputs.addWidget(self._buildSettings())

        outputForm = self._form()
        inputs.addLayout(outputForm)
        self.outputSelector = slicer.qMRMLNodeComboBox()
        self.outputSelector.nodeTypes = ["vtkMRMLTableNode"]
        self.outputSelector.noneEnabled = True
        self.outputSelector.noneDisplay = "New table"
        self.outputSelector.addEnabled = False
        self.outputSelector.removeEnabled = False
        self.outputSelector.toolTip = "Choose an existing table to add rows to it"
        self.outputSelector.setMRMLScene(slicer.mrmlScene)
        self.outputRow = self._addRow(outputForm, "Output", self.outputSelector)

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
        self.tableButton = qt.QPushButton("Show table")
        self.tableButton.clicked.connect(self.onShowTable)
        self.csvButton = qt.QPushButton("Export CSV")
        self.csvButton.toolTip = "Save the rows from this run"
        self.csvButton.clicked.connect(self.onExportCsv)
        self.mapButton = qt.QPushButton("Show map")
        self.mapButton.toolTip = "Overlay the first map on the volume in the slice views"
        self.mapButton.clicked.connect(self.onShowMap)
        for button in (self.tableButton, self.csvButton, self.mapButton):
            button.setVisible(False)
            statusRow.addWidget(button)
        body.addLayout(statusRow)

        self.maskSelector.currentNodeChanged.connect(self._onMaskChanged)
        self.modeCombo.currentIndexChanged.connect(self._onModeChanged)
        return card

    def _buildSegmentList(self) -> qt.QWidget:
        panel = qt.QWidget()
        column = qt.QVBoxLayout(panel)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(4)
        self.segmentList = qt.QListWidget()
        self.segmentList.setMaximumHeight(_LIST_HEIGHT)
        self.segmentList.setSelectionMode(qt.QAbstractItemView.NoSelection)
        self.segmentList.itemChanged.connect(self._showSegmentCount)
        column.addWidget(self.segmentList)
        row = qt.QHBoxLayout()
        row.setSpacing(4)
        self.segmentCount = qt.QLabel()
        self.segmentCount.setStyleSheet(f"color: {_muted()};")
        row.addWidget(self.segmentCount, 1)
        self.visibleButton = qt.QToolButton()
        self.visibleButton.setText("Visible")
        self.visibleButton.toolTip = "Check only the segments shown in the views"
        self.visibleButton.clicked.connect(self._checkVisible)
        self.allButton = qt.QToolButton()
        self.allButton.setText("All")
        self.allButton.clicked.connect(self._checkAll)
        self.noneButton = qt.QToolButton()
        self.noneButton.setText("None")
        self.noneButton.clicked.connect(self._checkNone)
        for button in (self.visibleButton, self.allButton, self.noneButton):
            row.addWidget(button)
        column.addLayout(row)
        return panel

    def _buildSettings(self) -> ctk.ctkCollapsibleButton:
        box = ctk.ctkCollapsibleButton()
        box.text = "Settings"
        box.collapsed = False
        column = qt.QVBoxLayout(box)
        column.setContentsMargins(0, 8, 0, 0)  # line the fields up with the card's
        column.setSpacing(8)

        fileForm = self._form()
        column.addLayout(fileForm)
        filePanel = qt.QWidget()
        fileRow = qt.QHBoxLayout(filePanel)
        fileRow.setContentsMargins(0, 0, 0, 0)
        self.paramsEdit = self._lineEdit(
            "Optional file", "PyRadiomics-style params file. It replaces the settings below."
        )
        self.paramsEdit.textChanged.connect(self._syncSettings)
        fileRow.addWidget(self.paramsEdit, 1)
        browse = qt.QPushButton("Browse")
        browse.clicked.connect(self.onBrowseParams)
        fileRow.addWidget(browse)
        self._addRow(fileForm, "Params YAML", filePanel)

        self.manualPanel = qt.QWidget()
        manual = self._form(self.manualPanel)
        column.addWidget(self.manualPanel)
        self.voxelFeatures = self._lineEdit(
            "Uses the feature classes below",
            "Features to map, as family_Feature names separated by commas. "
            "Clear it to map the default features of the checked classes.",
        )
        self.voxelFeatures.setText(
            ", ".join(
                f"{family}_{name}"
                for family, names in VOXEL_DEFAULT_FEATURES.items()
                for name in names
            )
        )
        self.voxelFeatures.textChanged.connect(self._syncSettings)
        self.voxelFeaturesRow = self._addRow(manual, "Voxel features", self.voxelFeatures)

        self.classChecks: dict[str, qt.QCheckBox] = {}
        for family in DEFAULT_FEATURE_CLASSES:
            check = qt.QCheckBox(FEATURE_FAMILY_LABELS[family])
            check.setChecked(True)
            self.classChecks[family] = check
        self.classChecks["shape"].toggled.connect(self._onShapeToggled)
        self._addRow(manual, "Feature classes", self._checkGrid(list(self.classChecks.values())))

        self.imageChecks: dict[str, qt.QCheckBox] = {}
        for kind, text in IMAGE_TYPES:
            check = qt.QCheckBox(text)
            check.setChecked(kind == "Original")
            self.imageChecks[kind] = check
        self.imageChecks["LoG"].toolTip = "Laplacian of Gaussian"
        self.imageChecks["LoG"].toggled.connect(self._syncSettings)
        self._addRow(manual, "Image types", self._checkGrid(list(self.imageChecks.values())))
        self.sigmaEdit = self._lineEdit("1.0, 2.0, 3.0", "Gaussian widths in mm, one image each")
        self.sigmaRow = self._addRow(manual, "LoG sigmas", self.sigmaEdit)

        self.binWidthEdit = self._lineEdit(
            "Default (25)", "Gray-level bin width in the volume's intensity units"
        )
        self._addRow(manual, "Bin width", self.binWidthEdit)
        self.spacingEdit = self._lineEdit(
            "Optional, such as 1, 1, 1", "Voxel spacing in mm to resample to, in x, y, z order"
        )
        self._addRow(manual, "Resample (mm)", self.spacingEdit)
        self.radiusEdit = self._lineEdit(
            "Default (1)", "Half-width in voxels of the neighborhood around each voxel"
        )
        self.radiusRow = self._addRow(manual, "Kernel radius", self.radiusEdit)

        optionsForm = self._form()
        column.addLayout(optionsForm)
        self.optionsEdit = self._lineEdit(
            "Optional JSON",
            'Extra extraction arguments as JSON. In voxel mode, {"max_scratch_mib": 2048} '
            "caps runtime voxel scratch.",
        )
        self._addRow(optionsForm, "Options", self.optionsEdit)
        return box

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
        if self._sceneCloseTag is not None:
            slicer.mrmlScene.RemoveObserver(self._sceneCloseTag)
            self._sceneCloseTag = None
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

    def _managed(self) -> bool:
        """Whether Slicer's own install runs the server, so this panel can change it."""
        return self.home.uv.exists() and self.server.owned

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
            "needs_radiomics": ("off", "Not installed"),
            "ready": ("ok", "Ready"),
            "running": ("busy", "Running"),
            "error": ("error", "Error"),
        }
        self._state = state
        tone, text = pills[state]
        color, background = _PILL[tone]
        self.pill.setText(f"\u25cf {text}")
        self.pill.setStyleSheet(
            f"color: {color}; background: {background}; border-radius: 10px;"
            " padding: 3px 10px; font-weight: 600;"
        )
        installing = state == "installing"
        adding = state == "needs_radiomics"
        installed = self._version is not None or self._connected
        can_start = (
            self.server.owned or self._version is not None or find_medmlx(self.home) is not None
        )
        disconnected = state == "error" and not installed and not can_start
        self.setupCard.setVisible(
            adding or (not installed and state in ("absent", "installing", "unsupported", "error"))
        )
        if adding:
            self.setupTitle.setText("Add radiomics")
            self.setupText.setText(_ADD_TEXT if self._managed() else _EXTERNAL_TEXT)
            self.installButton.setText("Install Radiomics" if self._managed() else "Check again")
        elif disconnected:
            self.setupTitle.setText("Connect to MedMLX")
            self.setupText.setText(
                "Could not reach the MedMLX server. Restart it or install MedMLX below."
            )
            self.installButton.setText("Check again")
        else:
            self.setupTitle.setText("Set up MedMLX")
            self.setupText.setText(detail if state == "unsupported" else _SETUP_TEXT)
            self.installButton.setText("Install MedMLX")
        self.installButton.setVisible(adding or state in ("absent", "error"))
        self.installProgress.setVisible(installing)
        self.installFooter.setVisible(installing or state == "error")
        self.installCancel.setVisible(installing)
        self.installCancel.setEnabled(installing)
        for label in self.stepLabels:
            label.setVisible(installing)
        # An update shows its progress and Cancel button in the run card.
        self.runCard.setEnabled(state in ("ready", "running", "updating"))
        self.runCard.setVisible(not adding and (installed or state in ("starting", "checking")))
        idle = adding or state in ("ready", "error")
        for button in (self.updateButton, self.uninstallButton):
            button.setEnabled(idle and self._version is not None)
        external = state != "error" and not self.server.owned and self._connected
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
        box.setWindowTitle(_WINDOW_TITLE)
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
            if not server_alive:
                self._connected = self._available = False
            self._showState("ready" if server_alive else "error")
        elif kind in ("install", "update") and cancelled:
            # Cancel can arrive after the files are in place, or with the server stopped.
            self._setRunning(False)
            self.runStatus.setText("")
            self._showState("checking")
            self._check()
        elif kind == "install":
            self._showState("error")
            for label in self.stepLabels:
                label.setVisible(True)
            self._setInstallSteps(self._installStep, failed=True)
            self.installButton.setText("Try again")
        elif kind == "uninstall":
            self._connected = self._available = False
            self._version = uninstall_version
            self.server.executable = uninstall_executable
            self._showState("error" if self._version else "absent")
        else:
            self._setRunning(False)
            self.runStatus.setText("")
            if not server_alive:
                self._connected = self._available = False
            if kind == "update" and self._connected and not self._available:
                self._showState("needs_radiomics")  # keep the button that can try again
            else:
                self._showState("ready" if self._available and server_alive else "error")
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
        if self._connected and not self.server.owned:
            lines.append(
                f'<span style="color:{muted}">Using a server started outside Slicer '
                f"(127.0.0.1:{self.server.port})</span>"
            )
        if self._version:
            lines.append(f'<span style="color:{muted}">{_tilde_path(self.home.root)}</span>')
        self.installInfo.setText("<br>".join(lines))

    # ------------------------------------------------------------------ startup

    def _connect(self, executable: Path | None) -> bool:
        """Reach the server from a worker thread and report whether it lists radiomics."""
        self.server.connect_or_start(executable, self._cancel)
        return McpHttpClient(self.server.endpoint).has_model(
            RADIOMICS_MODEL_ID, task="feature-extraction"
        )

    def _check(self) -> None:
        """Find an install or running server, start the server and look for radiomics."""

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
            available = self._connect(executable)
            self._post(lambda: self._ready(available))

        self._work("check", task)

    def _unsupported(self, problem: str) -> None:
        self._busy = ""
        self._showState("unsupported", problem)

    def _absent(self) -> None:
        self._busy = ""
        self._serverGeneration = self.server.generation
        self._version = None
        self._connected = self._available = False
        self._showState("absent")

    def _starting(self, version: str | None) -> None:
        self._version = version
        self._showState("starting")
        self.runStatus.setText(f'<span style="color:{_muted()}">Starting MedMLX…</span>')

    def _ready(self, available: bool) -> None:
        self._busy = ""
        self._serverGeneration = self.server.generation
        self._connected = True
        self._available = available
        self._clearError()
        self._setRunning(False)
        self.runStatus.setText("")
        self._showState("ready" if available else "needs_radiomics")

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

    def onSetup(self) -> None:
        """Install MedMLX, recheck a lost server, or add radiomics to an existing install."""
        if self._busy:
            return
        if self._state == "needs_radiomics":
            if self._managed():
                self._clearError()
                self._upgrade()
            else:
                self._clearError()
                self._showState("checking")
                self._check()
        elif self._state == "error" and self.installButton.text == "Check again":
            self._clearError()
            self._showState("checking")
            self._check()
        else:
            self.onInstall()

    def onInstall(self) -> None:
        """Install MedMLX privately and start its server."""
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
                available = self._connect(self.home.medmlx)
                self._post(lambda: self._ready(available))

        self._work("install", task)

    def _installed(self, version: str) -> None:
        self._version = version
        self._setInstallSteps(len(INSTALL_STEPS))
        self.installProgress.setValue(1000)
        self.installStatus.setText(f"MedMLX {version} installed.")
        self._showState("starting")

    # ------------------------------------------------------------------ inputs

    def _chooseInputs(self) -> None:
        """Start with the volume in the red view and the first segmentation."""
        composite = slicer.mrmlScene.GetSingletonNode("Red", "vtkMRMLSliceCompositeNode")
        node_id = composite.GetBackgroundVolumeID() if composite else None
        volume = slicer.mrmlScene.GetNodeByID(node_id) if node_id else None
        if volume and volume.GetClassName() == "vtkMRMLScalarVolumeNode":
            self.volumeSelector.setCurrentNode(volume)
        segmentation = slicer.mrmlScene.GetFirstNodeByClass("vtkMRMLSegmentationNode")
        if segmentation:
            self.maskSelector.setCurrentNode(segmentation)

    def _onMaskChanged(self, *_args: object) -> None:
        self._maskId = ""
        self._fillSegments()

    def _fillSegments(self) -> None:
        """List the mask's segments or labels, keeping the checks while the mask is the same."""
        node = self.maskSelector.currentNode()
        entries: list[tuple[str | int, str]] = []
        visible: set[str | int] = set()
        if isinstance(node, slicer.vtkMRMLLabelMapVolumeNode):
            entries = [*self.logic.labelmapEntries(node)]
            visible = {value for value, _name in entries}
        elif isinstance(node, slicer.vtkMRMLSegmentationNode):
            segmentation = node.GetSegmentation()
            for index in range(segmentation.GetNumberOfSegments()):
                segment_id = segmentation.GetNthSegmentID(index)
                entries.append((segment_id, segmentation.GetSegment(segment_id).GetName()))
            visible = self._visibleSegments(node)
        mask_id = node.GetID() if node else ""
        checked: set[str | int] = set()
        if mask_id == self._maskId and self.segmentList.count:
            checked = {key for key, _name in self._checkedEntries()}
        elif len(visible) <= _AUTO_SELECT_LIMIT:
            checked = visible
        self._maskId = mask_id
        self.segmentList.blockSignals(True)
        self.segmentList.clear()
        for index, (key, name) in enumerate(entries):
            self.segmentList.addItem(name)
            item = self.segmentList.item(index)
            item.setData(qt.Qt.UserRole, key)
            item.setCheckState(qt.Qt.Checked if key in checked else qt.Qt.Unchecked)
        self.segmentList.blockSignals(False)
        labelmap = isinstance(node, slicer.vtkMRMLLabelMapVolumeNode)
        self.segmentLabel.setText("Labels" if labelmap else "Segments")
        self.visibleButton.setVisible(not labelmap)
        self._showSegmentCount()

    @staticmethod
    def _visibleSegments(node: slicer.vtkMRMLSegmentationNode) -> set[str | int]:
        segmentation = node.GetSegmentation()
        ids = [
            segmentation.GetNthSegmentID(index)
            for index in range(segmentation.GetNumberOfSegments())
        ]
        display = node.GetDisplayNode()
        return {i for i in ids if display is None or display.GetSegmentVisibility(i)}

    def _checkedEntries(self) -> list[tuple[str | int, str]]:
        """Keys (segment ID or label value) and names of the checked rows."""
        entries: list[tuple[str | int, str]] = []
        for index in range(self.segmentList.count):
            item = self.segmentList.item(index)
            key = item.data(qt.Qt.UserRole)
            if item.checkState() == qt.Qt.Checked and isinstance(key, (str, int)):
                entries.append((key, item.text()))
        return entries

    def _setChecks(self, wanted: Callable[[object], bool]) -> None:
        self.segmentList.blockSignals(True)
        for index in range(self.segmentList.count):
            item = self.segmentList.item(index)
            state = qt.Qt.Checked if wanted(item.data(qt.Qt.UserRole)) else qt.Qt.Unchecked
            item.setCheckState(state)
        self.segmentList.blockSignals(False)
        self._showSegmentCount()

    def _checkVisible(self) -> None:
        node = self.maskSelector.currentNode()
        if isinstance(node, slicer.vtkMRMLSegmentationNode):
            visible = self._visibleSegments(node)
            self._setChecks(lambda key: key in visible)

    def _checkAll(self) -> None:
        self._setChecks(lambda _key: True)

    def _checkNone(self) -> None:
        self._setChecks(lambda _key: False)

    def _showSegmentCount(self, *_args: object) -> None:
        total = self.segmentList.count
        self.segmentCount.setText(
            f"{len(self._checkedEntries())} of {total} selected" if total else "None found"
        )

    # ------------------------------------------------------------------ settings

    def _voxelMode(self) -> bool:
        return self.modeCombo.currentIndex == 1

    def _onShapeToggled(self, checked: bool) -> None:
        if not self._voxelMode():
            self._roiShapeChecked = checked

    def _onModeChanged(self, *_args: object) -> None:
        voxel = self._voxelMode()
        shape = self.classChecks.get("shape")
        if shape is not None:
            shape.blockSignals(True)
            shape.setChecked(False if voxel else self._roiShapeChecked)
            shape.blockSignals(False)
        self._showRow(self.voxelFeaturesRow, voxel)
        self._showRow(self.radiusRow, voxel)
        self._showRow(self.outputRow, not voxel)
        self._syncSettings()

    def _syncSettings(self, *_args: object) -> None:
        """Enable the settings that apply to the current mode, params file and features."""
        manual = not self.paramsEdit.text.strip()
        self.manualPanel.setEnabled(manual)
        self.manualPanel.toolTip = "" if manual else _YAML_TOOLTIP
        voxel = self._voxelMode()
        named = voxel and bool(self.voxelFeatures.text.strip())
        for family, check in self.classChecks.items():
            roi_only = voxel and family in ROI_ONLY_FAMILIES
            check.setEnabled(not named and not roi_only)
            if not manual:
                check.toolTip = _YAML_TOOLTIP
            elif roi_only:
                check.toolTip = "Shape features are ROI-only"
            elif named:
                check.toolTip = "Clear Voxel features to choose whole classes"
            else:
                check.toolTip = ""
        self._showRow(self.sigmaRow, self.imageChecks["LoG"].isChecked())

    def onBrowseParams(self) -> None:
        """Choose a params file."""
        current = self.paramsEdit.text.strip()
        path = qt.QFileDialog.getOpenFileName(
            slicer.util.mainWindow(),
            "Choose a params file",
            str(Path(current).expanduser().parent if current else Path.home()),
            "YAML (*.yaml *.yml)",
        )
        if path:
            self.paramsEdit.setText(path)

    def _config(self) -> RadiomicsConfig:
        """Read the settings; raise ``ValueError`` with a message for the user."""
        voxel = self._voxelMode()
        extra = parse_extra_arguments(self.optionsEdit.text)
        params_text = self.paramsEdit.text.strip()
        if params_text:
            path = Path(params_text).expanduser()
            if path.suffix.lower() not in (".yaml", ".yml") or not path.is_file():
                raise ValueError("Params YAML must name an existing .yaml or .yml file.")
            return RadiomicsConfig(voxel=voxel, params_path=str(path), extra_options=extra)

        images = tuple(kind for kind, check in self.imageChecks.items() if check.isChecked())
        sigmas: tuple[float, ...] = ()
        if "LoG" in images:
            sigmas = parse_float_tuple(self.sigmaEdit.text, name="LoG sigmas")
        bin_width: float | None = None
        if self.binWidthEdit.text.strip():
            (bin_width,) = parse_float_tuple(
                self.binWidthEdit.text, expected_len=1, name="Bin width"
            )
        spacing: tuple[float, float, float] | None = None
        if self.spacingEdit.text.strip():
            x, y, z = parse_float_tuple(self.spacingEdit.text, expected_len=3, name="Resample (mm)")
            spacing = (x, y, z)
        radius: int | None = None
        radius_text = self.radiusEdit.text.strip()
        if voxel and radius_text:
            if not radius_text.isdecimal() or int(radius_text) < 1:
                raise ValueError("Kernel radius must be a whole number of voxels, 1 or more.")
            radius = int(radius_text)
        return RadiomicsConfig(
            voxel=voxel,
            feature_classes=tuple(f for f, check in self.classChecks.items() if check.isChecked()),
            explicit_features=parse_explicit_features(self.voxelFeatures.text) if voxel else None,
            image_types=images,
            log_sigmas=sigmas,
            bin_width=bin_width,
            resampled_spacing=spacing,
            kernel_radius=radius,
            extra_options=extra,
        )

    # ------------------------------------------------------------------ run

    def onRun(self) -> None:
        """Export the volume and masks, extract on the server and import the result."""
        if self._busy:
            return
        volume = self.volumeSelector.currentNode()
        mask = self.maskSelector.currentNode()
        entries = self._checkedEntries()
        if not isinstance(volume, slicer.vtkMRMLScalarVolumeNode):
            self._showError("Choose a volume.", "")
            return
        if mask is None:
            self._showError("Choose a segmentation or label map under Mask.", "")
            return
        if not entries:
            self._showError("Select at least one segment or label.", "")
            return
        try:
            config = self._config()
            # Report a bad setting before the exports, which take longer.
            build_radiomics_arguments("image", "mask", "output", config)
        except ValueError as error:
            self._showError(str(error), "")
            return
        self._clearError()

        # Include Slicer's exports and import in the elapsed time.
        started = time.monotonic()
        run_dir: Path | None = None
        slicer.app.setOverrideCursor(qt.QCursor(qt.Qt.WaitCursor))
        try:
            run_dir = Path(tempfile.mkdtemp(prefix="medmlx-", dir=slicer.app.temporaryPath))
            image_path = run_dir / "image.nii"
            self.logic.exportVolume(volume, image_path)
            if isinstance(mask, slicer.vtkMRMLLabelMapVolumeNode):
                labels = [(key, name) for key, name in entries if isinstance(key, int)]
                masks = self.logic.exportLabelmapMasks(mask, labels, volume, run_dir)
            else:
                ids = [key for key, _name in entries if isinstance(key, str)]
                masks = self.logic.exportSegmentationMasks(
                    cast("slicer.vtkMRMLSegmentationNode", mask), ids, volume, run_dir
                )
        except Exception as error:  # shown to the user; nothing is running yet
            if run_dir is not None:
                shutil.rmtree(run_dir, ignore_errors=True)
            if isinstance(error, MedMLXError):
                self._showError(str(error), "")
            else:
                self._showError("The input could not be prepared.", traceback.format_exc())
            return
        finally:
            slicer.app.restoreOverrideCursor()

        self._runDir = output_root = run_dir
        self._runVolume = volume
        self._runGeometry = self.logic.volumeGeometry(volume)
        self._runTarget = cast("slicer.vtkMRMLTableNode | None", self.outputSelector.currentNode())
        self._runSkipped = len(entries) - len(masks)
        self._runStarted = started
        self._setRunning(True)
        self._showState("running")
        name = volume.GetName()

        def status(text: str, fraction: float | None) -> None:
            self._post(lambda: self._runProgress(text, fraction))

        def task() -> None:
            try:
                with self.server.run_scope():
                    self.server.connect_or_start(
                        self.server.executable or find_medmlx(self.home), self._cancel
                    )
                    result = run_radiomics(
                        self.server.endpoint,
                        str(image_path),
                        name,
                        masks,
                        output_root,
                        config,
                        self._cancel,
                        status,
                    )
                self._post(lambda: self._finish(result))
            finally:
                if self._disposed:
                    shutil.rmtree(output_root, ignore_errors=True)

        self._work("run", task)

    def _setRunning(self, running: bool) -> None:
        self.runButton.setVisible(not running)
        self.runCancel.setVisible(running)
        self.runCancel.setEnabled(running)
        self.runProgress.setVisible(running)
        self.runProgress.setRange(0, 0)
        self.inputPanel.setEnabled(not running)
        for button in (self.tableButton, self.csvButton, self.mapButton):
            button.setVisible(False)
        if running:
            self._runText = ""

    def _runProgress(self, text: str, fraction: float | None) -> None:
        if self._busy != "run" or self._cancel.is_set():
            return
        self._runText = text
        self._showRunText()
        if not fraction:  # the first segment has nothing to measure progress against
            self.runProgress.setRange(0, 0)
        else:
            self.runProgress.setRange(0, 1000)
            self.runProgress.setValue(int(fraction * 1000))

    def _showRunText(self) -> None:
        elapsed = _format_seconds(time.monotonic() - self._runStarted)
        text = html.escape(self._runText or "Starting")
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
        self._runGeometry = None
        self._runTarget = None
        if self._runDir is not None:
            shutil.rmtree(self._runDir, ignore_errors=True)
            self._runDir = None

    def _finish(self, result: RadiomicsRunResult) -> None:
        if self._cancel.is_set():
            self._failed("run", "Cancelled.", "", cancelled=True, server_alive=True)
            return
        self._busy = ""
        started = self._runStarted
        self._runStarted = 0.0
        try:
            volume, target, geometry = self._runVolume, self._runTarget, self._runGeometry
            if volume is None or not slicer.mrmlScene.IsNodePresent(volume):
                raise MedMLXError("The input volume was removed while features were extracted.")
            if result.voxel:
                if geometry is not None and not self.logic.geometriesMatch(
                    geometry, self.logic.volumeGeometry(volume)
                ):
                    raise MedMLXError(
                        f"The geometry or parent transform of {volume.GetName()} changed while "
                        "voxel maps were extracted. Run again to import aligned maps."
                    )
                maps = self.logic.importVoxelMaps(result.maps, volume)
                self._lastVolume, self._lastMap = volume, maps[0]
                summary = _count(len(maps), "map")
            else:
                if target is not None and not slicer.mrmlScene.IsNodePresent(target):
                    raise MedMLXError("The output table was removed during the run.")
                self._lastTable = self.logic.importRoiTable(
                    result.rows, target, f"{volume.GetName()} radiomics"
                )
                self._lastRows = result.rows
                features = len({name for row in result.rows for name in row.features})
                summary = f"{_count(features, 'feature')} for {_count(len(result.rows), 'segment')}"
        except Exception as error:  # shown to the user; the panel must not stay in "running"
            if isinstance(error, MedMLXError):
                detail = str(error)
                headline = detail.splitlines()[0]
            else:
                headline = "The result could not be imported."
                detail = traceback.format_exc()
            self._setRunning(False)
            self.runStatus.setText("")
            self._showState("ready")
            self._showError(headline, detail)
            return
        finally:
            self._removeRunDir()
        self._setRunning(False)
        self._showState("ready")
        notes: list[str] = []
        if self._runSkipped:
            notes.append(f"Skipped {_count(self._runSkipped, 'empty segment')}.")
        if result.failures:
            failed = _count(len(result.failures), "segment")
            notes.append(f"{failed} failed.")
            detail = "\n".join(f"{name}: {message}" for name, message in result.failures)
            self._showError(f"Extraction failed for {failed}.", detail)
        note = "".join(f"<br>{line}" for line in notes)
        self.runStatus.setText(
            f'<span style="color:#34c759">\u2713</span>&nbsp; {summary}'
            f" in {_format_seconds(time.monotonic() - started)}{note}"
        )
        self.tableButton.setVisible(not result.voxel)
        self.csvButton.setVisible(not result.voxel)
        self.mapButton.setVisible(result.voxel)

    def onShowTable(self) -> None:
        """Open the last table below the slice and 3D views."""
        table = self._lastTable
        if table is None or not slicer.mrmlScene.IsNodePresent(table):
            self.tableButton.setVisible(False)
            return
        layout = slicer.app.layoutManager()
        if layout:
            layout.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpTableView)
        logic = slicer.app.applicationLogic()
        selection = logic.GetSelectionNode() if logic else None
        if logic is None or selection is None:
            self._showError(
                "Slicer cannot display tables without an active application layout.", ""
            )
            return
        selection.SetActiveTableID(table.GetID())
        logic.PropagateTableSelection()

    def onExportCsv(self) -> None:
        """Save the last run's rows as a CSV file."""
        table = self._lastTable
        if not self._lastRows or table is None or not slicer.mrmlScene.IsNodePresent(table):
            self._lastRows = ()
            self._lastTable = None
            self.tableButton.setVisible(False)
            self.csvButton.setVisible(False)
            return
        name = self._lastRows[0].volume.replace("/", "_")
        chosen = qt.QFileDialog.getSaveFileName(
            slicer.util.mainWindow(),
            "Export radiomics features",
            str(Path.home() / f"{name} radiomics.csv"),
            "CSV (*.csv)",
        )
        if not chosen:
            return
        try:
            write_radiomics_csv(Path(chosen), self._lastRows)
        except OSError as error:
            self._showError(f"The CSV file could not be saved. {error}", "")

    def onShowMap(self) -> None:
        """Overlay the first voxel map on its volume."""
        voxel_map, volume = self._lastMap, self._lastVolume
        if (
            voxel_map is None
            or volume is None
            or not slicer.mrmlScene.IsNodePresent(voxel_map)
            or not slicer.mrmlScene.IsNodePresent(volume)
        ):
            self.mapButton.setVisible(False)
            return
        slicer.util.setSliceViewerLayers(
            background=volume, foreground=voxel_map, foregroundOpacity=0.5, fit=False
        )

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
            slicer.util.infoDisplay(f"MedMLX {current} is up to date.", windowTitle=_WINDOW_TITLE)
            return
        if external:
            slicer.util.infoDisplay(
                f"MedMLX {latest} is available. Stop the server you started outside Slicer, "
                "then check again.",
                windowTitle=_WINDOW_TITLE,
            )
            return
        if slicer.util.confirmOkCancelDisplay(
            f"Update MedMLX {current} to {latest}? Runs stop while it updates.",
            windowTitle=_WINDOW_TITLE,
        ):
            self._upgrade()

    def _upgrade(self) -> None:
        """Install the current MedMLX requirement, which includes radiomics, and restart."""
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
                available = self._connect(self.home.medmlx)
                self._post(lambda: self._ready(available))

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
                available = self._connect(executable)
                self._post(lambda: self._ready(available))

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
                windowTitle=_WINDOW_TITLE,
            )
            return
        if not slicer.util.confirmOkCancelDisplay(
            "Uninstall MedMLX?\n\nThe MedMLX module uses the same install. "
            "Downloaded model weights stay in ~/.cache.",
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
        self._connected = self._available = False
        self._version = None
        self.server.executable = None
        self._showState("checking")
        self._check()


class MedMLXRadiomicsTest(_slm.ScriptedLoadableModuleTest):
    """Tests of the export and import paths; they need no MedMLX server."""

    def setUp(self) -> None:
        slicer.mrmlScene.Clear(0)

    def runTest(self) -> None:
        """Reload and Test calls this alone; unittest calls ``setUp`` and each test itself."""
        for test in (
            self.test_SegmentationExport,
            self.test_LabelmapExport,
            self.test_RoiTable,
            self.test_VoxelMaps,
        ):
            self.setUp()
            test()

    @staticmethod
    def _volume(array: object) -> slicer.vtkMRMLScalarVolumeNode:
        """Make a rotated, anisotropic volume under a parent transform."""
        import vtk

        volume = slicer.util.addVolumeFromArray(array)
        volume.SetName("CT")
        volume.SetSpacing(1.5, 0.8, 2.5)
        volume.SetOrigin(-10.0, 25.0, 7.0)
        volume.SetIJKToRASDirections(0, -1, 0, 1, 0, 0, 0, 0, 1)
        # A translation larger than the field of view exposes a lost parent transform.
        transform = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLinearTransformNode")
        matrix = vtk.vtkMatrix4x4()
        matrix.SetElement(0, 3, 37.0)
        transform.SetMatrixTransformToParent(matrix)
        volume.SetAndObserveTransformNodeID(transform.GetID())
        return volume

    def test_SegmentationExport(self) -> None:
        """Export overlapping segments, with and without the volume's parent transform."""
        import numpy as np
        import SimpleITK as sitk

        logic = MedMLXRadiomicsLogic()
        volume = self._volume(np.zeros((6, 8, 10), dtype=np.int16))  # K, J, I
        first = np.zeros((6, 8, 10), dtype=np.uint8)
        second = np.zeros((6, 8, 10), dtype=np.uint8)
        first[1:3, 2:5, 3:9] = 1
        second[2:5, 3:7, 5:10] = 1
        self.assertTrue(bool((first * second == 1).any()))
        segmentation = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode")
        segmentation.CreateDefaultDisplayNodes()
        segmentation.SetReferenceImageGeometryParameterFromVolumeNode(volume)
        segmentation.SetAndObserveTransformNodeID(volume.GetTransformNodeID())
        ids: list[str] = []
        for name, array in (("first", first), ("second", second), ("empty", None)):
            segment_id = segmentation.GetSegmentation().AddEmptySegment("", name)
            if array is not None:
                slicer.util.updateSegmentBinaryLabelmapFromArray(
                    array, segmentation, segment_id, volume
                )
            ids.append(segment_id)

        with tempfile.TemporaryDirectory(prefix="medmlx-test-") as scratch:
            folder = Path(scratch)
            logic.exportVolume(volume, folder / "image.nii")
            image = sitk.ReadImage(str(folder / "image.nii"))
            nodes = slicer.mrmlScene.GetNumberOfNodes()
            for hardened in (False, True):
                if hardened:  # same position in the scene, but no shared parent transform
                    segmentation.HardenTransform()
                    self.assertTrue(not segmentation.GetTransformNodeID())
                masks = logic.exportSegmentationMasks(segmentation, ids, volume, folder)
                self.assertEqual([mask.name for mask in masks], ["first", "second"])
                for mask, expected in zip(masks, (first, second)):
                    written = sitk.ReadImage(mask.mask_path)
                    self.assertEqual(written.GetSize(), image.GetSize())
                    self.assertEqual(written.GetSpacing(), image.GetSpacing())
                    self.assertEqual(written.GetOrigin(), image.GetOrigin())
                    self.assertEqual(written.GetDirection(), image.GetDirection())
                    self.assertEqual(sitk.GetArrayFromImage(written).dtype, np.uint8)
                    self.assertTrue(bool((sitk.GetArrayFromImage(written) == expected).all()))
                self.assertEqual(slicer.mrmlScene.GetNumberOfNodes(), nodes)
            with self.assertRaises(MedMLXError):
                logic.exportSegmentationMasks(segmentation, ids[2:], volume, folder)
        self.delayDisplay("Segmentation export passed")

    def test_LabelmapExport(self) -> None:
        """List label names and refuse a label map under another transform."""
        import numpy as np

        logic = MedMLXRadiomicsLogic()
        array = np.zeros((6, 8, 10), dtype=np.int16)
        volume = self._volume(array)
        array[1:3, 2:5, 3:9] = 2
        array[4, 1:3, 1:3] = 7
        labelmap = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", "labels")
        self.assertEqual(logic.labelmapEntries(labelmap), [])
        slicer.util.updateVolumeFromArray(labelmap, array)
        labelmap.CopyOrientation(volume)
        labelmap.CreateDefaultDisplayNodes()
        self.assertEqual(logic.labelmapEntries(labelmap), [(2, "Label 2"), (7, "Label 7")])
        colors = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLColorTableNode")
        colors.SetTypeToUser()
        colors.SetNumberOfColors(4)
        colors.SetColor(2, "liver", 1.0, 0.0, 0.0)
        display = labelmap.GetDisplayNode()
        self.assertIsNotNone(display)
        display.SetAndObserveColorNodeID(colors.GetID())
        entries = logic.labelmapEntries(labelmap)
        self.assertEqual(entries, [(2, "liver"), (7, "Label 7")])
        with tempfile.TemporaryDirectory(prefix="medmlx-test-") as scratch:
            folder = Path(scratch)
            with self.assertRaises(MedMLXError):
                logic.exportLabelmapMasks(labelmap, entries, volume, folder)
            labelmap.SetAndObserveTransformNodeID(volume.GetTransformNodeID())
            path = str(folder / "mask.nii")
            self.assertEqual(
                logic.exportLabelmapMasks(labelmap, entries, volume, folder),
                [SegmentMask("liver", path, 2), SegmentMask("Label 7", path, 7)],
            )
            self.assertTrue(Path(path).is_file())
        self.delayDisplay("Label map export passed")

    def test_RoiTable(self) -> None:
        """Create a table, append rows, and keep text columns under numeric table defaults."""
        logic = MedMLXRadiomicsLogic()
        mean, entropy, volume = "original_firstorder_Mean", "original_firstorder_Entropy", "CT"
        rows = [
            RadiomicsRow(volume, "liver", 1, {mean: "-12.5"}),
            RadiomicsRow(volume, "spleen", 1, {mean: "NaN"}),
        ]
        table = logic.importRoiTable(rows, None, "features")
        self.assertEqual(table.GetName(), "features")
        more = [RadiomicsRow("MR", "lesion", 3, {entropy: "1.23456789012"})]
        self.assertEqual(logic.importRoiTable(more, table, "unused"), table)
        columns = [table.GetColumnName(i) for i in range(table.GetNumberOfColumns())]
        self.assertEqual(columns, ["Volume", "Segment", "Label", mean, entropy])
        cells = [
            [table.GetCellText(row, column) for column in range(table.GetNumberOfColumns())]
            for row in range(table.GetNumberOfRows())
        ]
        self.assertEqual(
            cells,
            [
                ["CT", "liver", "1", "-12.5", ""],
                ["CT", "spleen", "1", "NaN", ""],
                ["MR", "lesion", "3", "", "1.23456789012"],
            ],
        )
        # Appending to an empty table with a numeric default column type must still create text
        # columns so identifiers and full precision survive.
        numeric_default = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLTableNode", "numeric_default")
        numeric_default.SetDefaultColumnType("double")
        logic.importRoiTable(
            [RadiomicsRow("CT", "liver", 1, {mean: "-1.1234567891"})], numeric_default, "unused"
        )
        self.assertEqual(numeric_default.GetCellText(0, 0), "CT")
        self.assertEqual(numeric_default.GetCellText(0, 1), "liver")
        self.assertEqual(numeric_default.GetCellText(0, 3), "-1.1234567891")
        self.delayDisplay("Table import passed")

    def test_VoxelMaps(self) -> None:
        """Import a map onto the volume's grid and under its parent transform."""
        import numpy as np
        import vtk

        logic = MedMLXRadiomicsLogic()
        array = np.zeros((6, 8, 10), dtype=np.float32)
        array[0, 1:3, 2] = 1.5
        array[4, 5, 6:] = -0.25
        volume = self._volume(array)
        snapshot = logic.volumeGeometry(volume)
        self.assertTrue(logic.geometriesMatch(snapshot, logic.volumeGeometry(volume)))
        with tempfile.TemporaryDirectory(prefix="medmlx-test-") as scratch:
            path = Path(scratch) / "map.nii.gz"
            logic.exportVolume(volume, path)
            nodes = logic.importVoxelMaps(
                [VoxelMap("liver", "original_firstorder_Mean", str(path))], volume
            )
        self.assertEqual(len(nodes), 1)
        loaded = nodes[0]
        self.assertEqual(loaded.GetName(), "CT liver original_firstorder_Mean")
        self.assertEqual(loaded.GetTransformNodeID(), volume.GetTransformNodeID())
        self.assertTrue(bool((slicer.util.arrayFromVolume(loaded) == array).all()))
        actual, expected = vtk.vtkMatrix4x4(), vtk.vtkMatrix4x4()
        loaded.GetIJKToRASMatrix(actual)
        volume.GetIJKToRASMatrix(expected)
        for row in range(4):
            for column in range(4):
                difference = actual.GetElement(row, column) - expected.GetElement(row, column)
                self.assertTrue(abs(difference) < 1e-5)
        # The source file is gone, so saving the scene must write the map again.
        self.assertTrue(loaded.GetModifiedSinceRead())
        volume.SetAndObserveTransformNodeID(None)
        self.assertTrue(not logic.geometriesMatch(snapshot, logic.volumeGeometry(volume)))
        self.delayDisplay("Voxel map import passed")
