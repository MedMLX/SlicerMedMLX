"""Segment Editor effect that runs MedMLX models on the segmentation being edited.

nnInteractive and MedSAM2 turn points, boxes and scribbles into the selected segment. Other
models add their structures to the segmentation. Slicer loads this file by path.
"""

from __future__ import annotations

import math
import shutil
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import qt
import slicer
import vtk
from SegmentEditorEffects import AbstractScriptedSegmentEditorEffect

from MedMLX import ControlForm, MedMLXLogic, PreparedRun, RunRequest, TaskQueue
from MedMLXLib.client import McpHttpClient, MedMLXCancelledError, MedMLXError, extract_artifacts
from MedMLXLib.install import default_home, find_medmlx, platform_problem
from MedMLXLib.interactive import InteractiveSession, PromptMarkups, viewed_slice
from MedMLXLib.models import filter_models, guide_for
from MedMLXLib.server import shared_server
from MedMLXLib.slicer_io import (
    export_segmentation_labelmap,
    export_voxels,
    load_labelmap,
    world_to_ijk,
)

if TYPE_CHECKING:
    import qSlicerSegmentationsEditorEffectsPythonQt as effects
    from numpy.typing import NDArray

    from MedMLXLib.client import JobResult, ModelDetails, ModelInfo, RuntimeInfo

_INTERACTIVE = {"nninteractive": "nnInteractive", "medsam2": "MedSAM2"}
_AUTOMATIC = {"totalsegmentator": "TotalSegmentator"}
Voxel = tuple[int, int, int]
Target = tuple[str, str, str]
"""IDs of the source volume, the segmentation and the selected segment."""
_GREEN, _RED = (0.2, 0.8, 0.3), (0.95, 0.25, 0.2)


class Scribbles:
    """Freehand strokes on slices, shown in the label layer until the next reset."""

    def __init__(self) -> None:
        self._strokes: dict[int, list[set[Voxel]]] = {1: [], 0: []}
        self._waiting: dict[int, list[set[Voxel]]] = {1: [], 0: []}
        self._files: list[tuple[str, int]] = []
        self._written = 0  # never reset: nnInteractive tells scribbles apart by file name
        self._volume: slicer.vtkMRMLScalarVolumeNode | None = None
        self._preview: slicer.vtkMRMLLabelMapVolumeNode | None = None
        self._colors: slicer.vtkMRMLColorTableNode | None = None
        self._label = 1
        self._disk: list[Voxel] = []
        self._current: set[Voxel] = set()
        self._last: tuple[float, float, float] | None = None

    @property
    def empty(self) -> bool:
        return not any(self._strokes.values())

    def counts(self) -> tuple[int, int]:
        return len(self._strokes[1]), len(self._strokes[0])

    def begin(
        self, volume: slicer.vtkMRMLScalarVolumeNode, label: int, axis: int, radius_mm: float
    ) -> None:
        """Start a stroke. ``axis`` is the volume axis that the view looks along."""
        self._volume, self._label = volume, label
        self._current, self._last = set(), None
        spacing = volume.GetSpacing()
        # Voxels within the brush, on the one slice the user sees.
        reach = [0 if n == axis else math.floor(radius_mm / spacing[n]) for n in range(3)]
        spans = [range(-steps, steps + 1) for steps in reach]
        self._disk = [
            (i, j, k)
            for i in spans[0]
            for j in spans[1]
            for k in spans[2]
            if math.hypot(i * spacing[0], j * spacing[1], k * spacing[2]) <= radius_mm
        ] or [(0, 0, 0)]

    def extend(self, world: tuple[float, float, float]) -> None:
        """Continue the stroke to a world position."""
        volume = self._volume
        if volume is None:
            return
        here = world_to_ijk(volume, world)
        start = self._last or here
        steps = max(1, math.ceil(max(abs(b - a) for a, b in zip(start, here))))
        centers = {
            tuple(math.floor(a + (b - a) * step / steps + 0.5) for a, b in zip(start, here))
            for step in range(steps + 1)
        }
        ni, nj, nk = volume.GetImageData().GetDimensions()
        voxels = {
            (ci + i, cj + j, ck + k)
            for ci, cj, ck in centers
            for i, j, k in self._disk
            if 0 <= ci + i < ni and 0 <= cj + j < nj and 0 <= ck + k < nk
        }
        self._last = here
        added = voxels - self._current
        if added:
            self._current |= added
            self._draw(volume, added)

    def end(self) -> bool:
        """Finish the stroke, and report whether it marked anything."""
        stroke, self._current, self._last = self._current, set(), None
        if stroke:
            self._strokes[self._label].append(stroke)
            self._waiting[self._label].append(stroke)
        return bool(stroke)

    def voxels(self, label: int) -> set[Voxel]:
        """All I, J, K voxels marked with ``label``."""
        return set[Voxel]().union(*self._strokes[label])

    def export(
        self, volume: slicer.vtkMRMLScalarVolumeNode, folder: Path
    ) -> tuple[tuple[str, int], ...]:
        """Write strokes made since the last call, and list every file of this object."""
        for label, strokes in self._waiting.items():
            if strokes:
                path = folder / f"scribble_{self._written:04d}.nii"
                self._written += 1
                export_voxels(set[Voxel]().union(*strokes), volume, path)
                self._files.append((str(path), label))
                strokes.clear()
        return tuple(self._files)

    def forget_files(self) -> None:
        """Write every stroke again next time, because the folder is gone."""
        self._files.clear()
        self._waiting = {label: list(strokes) for label, strokes in self._strokes.items()}

    def _draw(self, volume: slicer.vtkMRMLScalarVolumeNode, voxels: set[Voxel]) -> None:
        preview = self._preview
        if preview is None or not slicer.mrmlScene.IsNodePresent(preview):
            preview = self._create_preview(volume)
        array = cast("NDArray[np.uint8]", slicer.util.arrayFromVolume(preview))
        value = 1 if self._label else 2
        for i, j, k in voxels:
            array[k, j, i] = value
        slicer.util.arrayFromVolumeModified(preview)

    def _create_preview(
        self, volume: slicer.vtkMRMLScalarVolumeNode
    ) -> slicer.vtkMRMLLabelMapVolumeNode:
        colors = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLColorTableNode", "MedMLX scribbles")
        colors.SetTypeToUser()
        colors.SetNumberOfColors(3)
        colors.SetColor(0, "none", 0.0, 0.0, 0.0, 0.0)
        colors.SetColor(1, "include", *_GREEN, 1.0)
        colors.SetColor(2, "exclude", *_RED, 1.0)
        preview = slicer.mrmlScene.AddNewNodeByClass(
            "vtkMRMLLabelMapVolumeNode", "MedMLX scribbles"
        )
        for node in (colors, preview):
            node.SetHideFromEditors(True)
            node.SetSaveWithScene(False)
        shape = slicer.util.arrayFromVolume(volume).shape[:3]
        slicer.util.updateVolumeFromArray(preview, np.zeros(shape, dtype=np.uint8))
        preview.CopyOrientation(volume)
        preview.SetAndObserveTransformNodeID(volume.GetTransformNodeID())
        preview.CreateDefaultDisplayNodes()
        preview.GetDisplayNode().SetAndObserveColorNodeID(colors.GetID())
        self._preview, self._colors = preview, colors
        self.show(True)
        return preview

    def show(self, visible: bool) -> None:
        """Show or hide the strokes in the slice views."""
        preview = self._preview
        if preview is not None and slicer.mrmlScene.IsNodePresent(preview):
            slicer.util.setSliceViewerLayers(label=preview if visible else None, labelOpacity=0.6)

    def clear(self) -> None:
        self.show(False)
        for node in (self._preview, self._colors):
            if node is not None and slicer.mrmlScene.IsNodePresent(node):
                slicer.mrmlScene.RemoveNode(node)
        self._preview = self._colors = self._volume = None
        self._strokes, self._waiting = {1: [], 0: []}, {1: [], 0: []}
        self._files.clear()
        self._current = set()


class SegmentEditorEffect(AbstractScriptedSegmentEditorEffect):
    """The MedMLX effect: one model menu, prompts when the model takes them, and Predict."""

    def __init__(self, scriptedEffect: effects.qSlicerSegmentEditorScriptedEffect) -> None:
        scriptedEffect.name = "MedMLX"
        scriptedEffect.title = "MedMLX"
        scriptedEffect.perSegment = False
        scriptedEffect.requireSegments = False  # automatic models add their own
        super().__init__(scriptedEffect)
        self.scribbles = Scribbles()
        self._markups = PromptMarkups(self._onPromptsChanged)
        self._logic = MedMLXLogic()
        self._home = default_home()
        self._server = shared_server(self._home)
        self._tasks: TaskQueue | None = None
        self._cancel = threading.Event()
        self._built = False
        self._busy = False
        self._started = 0.0
        self._statusText = ""
        self._dirty = False
        self._scribbleLabel: int | None = None
        self._details: dict[str, ModelDetails] = {}
        self._controlValues: dict[str, dict[str, object]] = {}
        self._runtime: RuntimeInfo | None = None
        self._shownModel = ""
        self._target: Target = ("", "", "")
        self._active = False
        # Where the current run will write. None when its result is no longer wanted.
        self._runTarget: Target | None = None
        self._runDir: Path | None = None  # inputs and outputs of a whole-scan run
        self._session: InteractiveSession | None = None
        self._prepared: PreparedRun | None = None
        # A mask of the segment before its first prompt. None until the first prediction.
        self._initialMask: str | None = None
        self._maskCount = 0

    # ------------------------------------------------------------------ effect API

    def clone(self) -> effects.qSlicerSegmentEditorScriptedEffect:
        """Slicer makes one copy for each Segment Editor."""
        import qSlicerSegmentationsEditorEffectsPythonQt as effects

        copy = effects.qSlicerSegmentEditorScriptedEffect(None)
        copy.setPythonSource(Path(__file__).as_posix())
        return copy

    def icon(self) -> qt.QIcon:
        path = Path(__file__).parents[1] / "Resources" / "Icons" / "MedMLX.png"
        return qt.QIcon(str(path)) if path.is_file() else qt.QIcon()

    def helpText(self) -> str:
        return (
            "<html>Segment with MedMLX models on this Mac.<br>"
            "<b>nnInteractive</b> and <b>MedSAM2</b> outline the object you mark with points, a "
            "box or scribbles, and write it to the selected segment.<br>"
            "<b>Other models</b> add their structures to this segmentation.</html>"
        )

    def setupOptionsFrame(self) -> None:
        panel = qt.QWidget()
        column = qt.QVBoxLayout(panel)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)

        self.modelCombo = qt.QComboBox()
        self.modelCombo.setSizeAdjustPolicy(qt.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.modelCombo.setMinimumContentsLength(16)
        self._fillModels([])
        self.modelCombo.currentIndexChanged.connect(self._onModelChosen)
        column.addWidget(self.modelCombo)
        self.controls = ControlForm(self._onControlsChanged)
        column.addWidget(self.controls.widget)
        column.addWidget(self._buildPrompts())
        self.replaceCheck = qt.QCheckBox("Replace existing segments")
        self.replaceCheck.toolTip = "Replace segments that have the same names as new ones"
        self.replaceCheck.toggled.connect(self.updateMRMLFromGUI)
        column.addWidget(self.replaceCheck)

        row = qt.QHBoxLayout()
        self.applyButton = qt.QPushButton("Predict")
        self.applyButton.clicked.connect(self.onApply)
        row.addWidget(self.applyButton, 1)
        self.cancelButton = qt.QPushButton("Cancel")
        self.cancelButton.clicked.connect(self.onCancel)
        row.addWidget(self.cancelButton, 1)
        self.endButton = qt.QPushButton("End live session")
        self.endButton.toolTip = "Unload the model. Segments stay."
        self.endButton.clicked.connect(self.onEndSession)
        row.addWidget(self.endButton)
        column.addLayout(row)
        self.progress = qt.QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 0)
        column.addWidget(self.progress)
        self.statusLabel = qt.QLabel()
        self.statusLabel.setWordWrap(True)
        column.addWidget(self.statusLabel)
        self.installButton = qt.QPushButton("Open the MedMLX module")
        self.installButton.clicked.connect(self._openModule)
        self.installButton.setVisible(False)
        column.addWidget(self.installButton)

        self.scriptedEffect.addOptionsWidget(panel)
        self._panel = panel
        self._built = True
        self._showModel(self._modelId())
        self._refresh()

    def _buildPrompts(self) -> qt.QWidget:
        self.promptPanel = qt.QWidget()
        body = qt.QVBoxLayout(self.promptPanel)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(6)
        tools = qt.QHBoxLayout()
        for text, tip, slot in (
            ("+ Point", "Click inside the object. Right-click to stop.", self._placeInclude),
            ("\u2212 Point", "Click on voxels to leave out.", self._placeExclude),
            ("Box ROI", "Click two opposite corners around the object", self._placeBox),
        ):
            button = qt.QPushButton(text)
            button.toolTip = tip
            button.clicked.connect(slot)
            tools.addWidget(button)
        body.addLayout(tools)

        self.scribbleRow = qt.QWidget()
        brush = qt.QHBoxLayout(self.scribbleRow)
        brush.setContentsMargins(0, 0, 0, 0)
        self.includeButton = qt.QPushButton("+ Scribble")
        self.includeButton.toolTip = "Drag over the object in a slice view"
        self.excludeButton = qt.QPushButton("\u2212 Scribble")
        self.excludeButton.toolTip = "Drag over an area to leave out"
        for button, slot in (
            (self.includeButton, self._scribbleInclude),
            (self.excludeButton, self._scribbleExclude),
        ):
            button.setCheckable(True)
            button.clicked.connect(slot)
            brush.addWidget(button)
        self.brushSpin = qt.QDoubleSpinBox()
        self.brushSpin.setRange(0.1, 20.0)
        self.brushSpin.setDecimals(1)
        self.brushSpin.setSuffix(" mm")
        self.brushSpin.toolTip = "Scribble radius"
        self.brushSpin.valueChanged.connect(self.updateMRMLFromGUI)
        brush.addWidget(self.brushSpin)
        body.addWidget(self.scribbleRow)

        self.refineCheck = qt.QCheckBox("Start from the selected segment")
        self.refineCheck.toolTip = "Refine what the segment already holds instead of replacing it"
        self.refineCheck.toggled.connect(self.updateMRMLFromGUI)
        body.addWidget(self.refineCheck)
        more = qt.QHBoxLayout()
        self.resetButton = qt.QPushButton("Reset prompts")
        self.resetButton.toolTip = "Clear the prompts. The segment stays."
        self.resetButton.clicked.connect(self.resetPrompts)
        more.addWidget(self.resetButton)
        self.autoCheck = qt.QCheckBox("Auto-run on click")
        self.autoCheck.toolTip = "After the first prediction, predict again after every prompt"
        self.autoCheck.toggled.connect(self.updateMRMLFromGUI)
        more.addWidget(self.autoCheck)
        more.addStretch(1)
        body.addLayout(more)
        self.promptLabel = qt.QLabel()
        self.promptLabel.setWordWrap(True)
        body.addWidget(self.promptLabel)
        return self.promptPanel

    def setMRMLDefaults(self) -> None:
        for name, value in (
            ("Model", "nninteractive"),
            ("BrushRadiusMm", "3"),
            ("AutoRun", "0"),
            ("StartFromSegment", "1"),
            ("ReplaceExisting", "1"),
        ):
            self.scriptedEffect.setParameterDefault(name, value)

    def updateGUIFromMRML(self) -> None:
        if not self._built:
            return
        model_id = self.scriptedEffect.parameter("Model")
        widgets: tuple[qt.QWidget, ...] = (
            self.modelCombo,
            self.brushSpin,
            self.autoCheck,
            self.refineCheck,
            self.replaceCheck,
        )
        for widget in widgets:
            widget.blockSignals(True)
        index = self.modelCombo.findData(model_id)
        if index >= 0:
            self.modelCombo.setCurrentIndex(index)
        self.brushSpin.setValue(self.scriptedEffect.doubleParameter("BrushRadiusMm"))
        self.autoCheck.setChecked(self.scriptedEffect.integerParameter("AutoRun") != 0)
        self.refineCheck.setChecked(self.scriptedEffect.integerParameter("StartFromSegment") != 0)
        self.replaceCheck.setChecked(self.scriptedEffect.integerParameter("ReplaceExisting") != 0)
        for widget in widgets:
            widget.blockSignals(False)
        self._followTarget()
        self._showModel(self._modelId())
        self._refresh()

    def updateMRMLFromGUI(self, *_args: object) -> None:
        if not self._built:
            return
        for name, value in (
            ("Model", self._modelId()),
            ("BrushRadiusMm", str(self.brushSpin.value)),
            ("AutoRun", str(int(self.autoCheck.isChecked()))),
            ("StartFromSegment", str(int(self.refineCheck.isChecked()))),
            ("ReplaceExisting", str(int(self.replaceCheck.isChecked()))),
        ):
            self.scriptedEffect.setParameter(name, value)

    def activate(self) -> None:
        if not self._built:
            return
        self._active = True
        self._markups.show(True)
        self.scribbles.show(True)
        if self._tasks is None:
            self._tasks = TaskQueue(self._panel, self._tick)
        if self._runtime is None and not self._busy and not slicer.app.testingEnabled():
            self._connect(None)

    def deactivate(self) -> None:
        """Hide the prompts and stop a run. An idle model stays loaded for the next prompt."""
        self._active = False
        if not self._built:
            return
        self._stopRun()
        self._setScribble(None)
        self._markups.stop_placing()
        self._markups.show(False)
        self.scribbles.show(False)

    def cleanup(self) -> None:
        """Release the prompts and the model before Slicer deletes the effect."""
        self._cancel.set()
        self._active, self._runTarget = False, None
        self._clearPrompts()
        self._endSession()
        if self._tasks is not None:
            self._tasks.stop()
            self._tasks = None
        self._removeRunDir()  # the callback that removes it will not run any more
        self._built = False

    def interactionNodeModified(self, _interactionNode: object) -> None:
        """Placing Markups must not turn the effect off, which is Slicer's default."""

    def processInteractionEvents(
        self,
        callerInteractor: vtk.vtkRenderWindowInteractor,
        eventId: int,
        viewWidget: slicer.qMRMLSliceWidget,
    ) -> bool:
        """Draw scribbles with the left mouse button."""
        label = self._scribbleLabel
        if label is None or viewWidget.className() != "qMRMLSliceWidget":
            return False
        if eventId == vtk.vtkCommand.LeftButtonPressEvent:
            volume = self._volume()
            modified = (
                callerInteractor.GetShiftKey()
                or callerInteractor.GetControlKey()
                or callerInteractor.GetAltKey()
            )
            if volume is None or self._busy or modified:
                return False
            axis, _ = viewed_slice(volume, viewWidget.mrmlSliceNode())
            self.scribbles.begin(volume, label, axis, self.brushSpin.value)
            self._drawing = True
        elif not self._drawing:
            return False
        elif eventId == vtk.vtkCommand.LeftButtonReleaseEvent:
            self._drawing = False
            if self.scribbles.end():
                self._dirty = True
            return True
        elif eventId != vtk.vtkCommand.MouseMoveEvent:
            return False
        x, y, z = self.xyToRas(callerInteractor.GetEventPosition(), viewWidget)
        self.scribbles.extend((x, y, z))
        return True

    _drawing = False

    # ------------------------------------------------------------------ models

    def _modelId(self) -> str:
        return str(self.modelCombo.itemData(self.modelCombo.currentIndex) or "nninteractive")

    def _fillModels(self, models: list[ModelInfo]) -> None:
        """List the interactive models, then the automatic ones."""
        found = {
            model.id: model.label
            for model in filter_models(models)
            if model.task == "segmentation"
            and guide_for(model.id).interactive_kind not in ("nninteractive", "medsam2", "sam3")
        }
        chosen = self.scriptedEffect.parameter("Model") if self._built else ""
        self.modelCombo.blockSignals(True)
        self.modelCombo.clear()
        for model_id, label in _INTERACTIVE.items():
            self.modelCombo.addItem(label, model_id)
        self.modelCombo.insertSeparator(self.modelCombo.count)
        for model_id, label in (found or _AUTOMATIC).items():
            self.modelCombo.addItem(label, model_id)
        self.modelCombo.setCurrentIndex(max(self.modelCombo.findData(chosen), 0))
        self.modelCombo.blockSignals(False)

    def _onModelChosen(self, _index: int) -> None:
        self.updateMRMLFromGUI()
        self._showModel(self._modelId())
        self._refresh()

    def _showModel(self, model_id: str) -> None:
        if model_id == self._shownModel:
            return
        self._shownModel = model_id
        self._stopRun()
        self._endSession()
        self._setScribble(None)
        if guide_for(model_id).interactive_kind != "nninteractive":
            self.scribbles.clear()
        guide = guide_for(model_id)
        self.controls.build(guide.controls, self._controlValues.get(model_id, {}))
        interactive = model_id in _INTERACTIVE
        self.promptPanel.setVisible(interactive)
        self.scribbleRow.setVisible(model_id == "nninteractive")
        self.refineCheck.setVisible(model_id == "nninteractive")
        self.replaceCheck.setVisible(not interactive)
        self.statusLabel.setText("" if interactive else guide.note)

    def _onControlsChanged(self) -> None:
        self._controlValues[self._shownModel] = self.controls.values()
        self._endSession()  # the next prediction loads the model with the new settings
        self._refresh()

    # ------------------------------------------------------------------ target

    def _volume(self) -> slicer.vtkMRMLScalarVolumeNode | None:
        node = self.scriptedEffect.parameterSetNode()
        return None if node is None else node.GetSourceVolumeNode()

    def _currentTarget(self) -> Target:
        node = self.scriptedEffect.parameterSetNode()
        volume = self._volume()
        segmentation = None if node is None else node.GetSegmentationNode()
        return (
            "" if volume is None else volume.GetID(),
            "" if segmentation is None else segmentation.GetID(),
            "" if node is None else node.GetSelectedSegmentID() or "",
        )

    def _followTarget(self) -> None:
        """Start a new object when the user picks another segment, scan or segmentation."""
        target = self._currentTarget()
        if target == self._target:
            return
        other_scan = target[0] != self._target[0]
        self._target = target
        self._stopRun()
        self._clearPrompts()
        if other_scan:
            self._endSession()

    def _stopRun(self) -> None:
        """Cancel the current run, because the place for its result is gone."""
        if self._runTarget is not None:
            self._runTarget = None
            if self._busy:
                self.onCancel()

    def _accepts(self, target: Target) -> bool:
        """Whether a result may be written to ``target`` now. It is accepted only once."""
        wanted, self._runTarget = self._runTarget, None
        return (
            self._active
            and not self._cancel.is_set()
            and target == wanted
            and target == self._currentTarget()
        )

    def _selectSegment(
        self,
        node: slicer.vtkMRMLSegmentEditorNode,
        segmentation: slicer.vtkMRMLSegmentationNode,
    ) -> str:
        """The segment to write, added when the segmentation has none selected."""
        selected = node.GetSelectedSegmentID() or ""
        if selected and segmentation.GetSegmentation().GetSegmentIndex(selected) >= 0:
            return selected
        segment_id = segmentation.GetSegmentation().AddEmptySegment("", "object_1")
        self._target = (self._target[0], self._target[1], segment_id)  # keep the prompts
        node.SetSelectedSegmentID(segment_id)
        return segment_id

    # ------------------------------------------------------------------ prompts

    def _onPromptsChanged(self) -> None:
        self._dirty = True  # handled in _tick, outside the Markups event

    def _place(self, kind: str) -> None:
        if self._volume() is None:
            self._say("Choose a source volume first.")
            return
        self._setScribble(None)
        self._markups.place(kind)

    def _placeInclude(self) -> None:
        self._place("positive")

    def _placeExclude(self) -> None:
        self._place("negative")

    def _placeBox(self) -> None:
        self._place("box")

    def _scribbleInclude(self) -> None:
        self._setScribble(1 if self.includeButton.checked else None)

    def _scribbleExclude(self) -> None:
        self._setScribble(0 if self.excludeButton.checked else None)

    def _setScribble(self, label: int | None) -> None:
        self._scribbleLabel = label
        self._drawing = False
        self.includeButton.setChecked(label == 1)
        self.excludeButton.setChecked(label == 0)
        if label is not None:
            self._markups.stop_placing()

    def _clearPrompts(self) -> None:
        if self._session is not None:
            self._session.reset()  # the model must not carry this object into the next one
        self._markups.clear()
        self.scribbles.clear()
        self._initialMask = None
        self._dirty = False

    def resetPrompts(self) -> None:
        """Clear the prompts and start over on the selected segment."""
        if self._busy:
            return
        self._clearPrompts()
        self._say("")
        self._refresh()

    def _hasPrompts(self) -> bool:
        return any(self._markups.counts()) or not self.scribbles.empty

    def _refresh(self) -> None:
        positive, negative, box = self._markups.counts()
        drawn, erased = self.scribbles.counts()
        parts = [
            f"{count} {name}"
            for count, name in (
                (positive, "include"),
                (negative, "exclude"),
                (int(box), "box"),
                (drawn, "include scribbles" if drawn > 1 else "include scribble"),
                (erased, "exclude scribbles" if erased > 1 else "exclude scribble"),
            )
            if count
        ]
        self.promptLabel.setText("Prompts: " + (" \u00b7 ".join(parts) or "none yet"))
        interactive = self._modelId() in _INTERACTIVE
        self.applyButton.setText("Predict" if interactive else "Run")
        self.applyButton.setVisible(not self._busy)
        self.cancelButton.setVisible(self._busy)
        self.progress.setVisible(self._busy)
        self.endButton.setVisible(self._session is not None and not self._busy)
        for widget in (self.modelCombo, self.controls.widget, self.promptPanel, self.replaceCheck):
            widget.setEnabled(not self._busy)

    def _say(self, text: str) -> None:
        self.statusLabel.setText(text)

    # ------------------------------------------------------------------ work

    def _tick(self) -> None:
        if self._busy and self._statusText:
            seconds = int(time.monotonic() - self._started)
            self._say(f"{self._statusText} \u00b7 {seconds // 60}:{seconds % 60:02d}")
        self._followTarget()  # the editor does not report a new segment to its effects
        if self._dirty:
            self._dirty = False
            self._refresh()
            session = self._session
            if session is None or not session.is_open or not self.autoCheck.isChecked():
                return
            if not self._active:
                return
            if self._busy:
                self._dirty = True  # predict when the current step ends
            elif self._hasPrompts():
                self.onApply()

    def _status(self, text: str, fraction: float | None) -> None:
        """Report progress from a worker thread."""

        def show() -> None:
            if self._busy and not self._cancel.is_set():
                self._statusText = text
                if fraction is None:
                    self.progress.setRange(0, 0)
                else:
                    self.progress.setRange(0, 1000)
                    self.progress.setValue(int(fraction * 1000))

        self._post(show)

    def _post(self, call: Callable[[], None]) -> None:
        tasks = self._tasks
        if tasks is not None:
            tasks.post(call)

    def _work(self, text: str, task: Callable[[], None]) -> None:
        if self._tasks is None:
            return
        self._busy, self._started, self._statusText = True, time.monotonic(), text
        self._cancel = threading.Event()
        self.progress.setRange(0, 0)
        self._refresh()
        self._tasks.run(task, self._failed, self._cancel)

    def _end(self, text: str = "") -> None:
        self._busy, self._statusText = False, ""
        self._say(text)
        self._refresh()

    def _failed(self, summary: str, detail: str, _cancelled: bool) -> None:
        self._removeRunDir()
        self._end(summary)
        self.statusLabel.toolTip = detail

    def onCancel(self) -> None:
        """Stop the download, the run or the prediction."""
        self._cancel.set()
        self._statusText = ""
        self._say("Cancelling\u2026")
        session = self._session
        if session is not None:
            # A session step has no cancel of its own. Stopping the worker ends it.
            threading.Thread(target=session.cancel, daemon=True).start()

    def _connect(self, then: Callable[[], None] | None) -> None:
        """Find or start the server and list its models, then continue with ``then``."""

        def task() -> None:
            problem = platform_problem()
            if problem:
                raise MedMLXError(problem)
            executable = self._server.executable or find_medmlx(self._home)
            if executable is None and not McpHttpClient(self._server.endpoint).ping():
                self._post(self._absent)
                return
            self._server.connect_or_start(executable, self._cancel)
            client = McpHttpClient(self._server.endpoint)
            runtime, models = client.runtime_info(), client.list_models(None)
            self._post(lambda: self._connected(runtime, models, then))

        self._work("Starting MedMLX", task)

    def _absent(self) -> None:
        self._end("MedMLX is not installed yet. Install it in the MedMLX module.")
        self.installButton.setVisible(True)

    def _openModule(self) -> None:
        slicer.util.selectModule("MedMLX")

    def _connected(
        self, runtime: RuntimeInfo, models: list[ModelInfo], then: Callable[[], None] | None
    ) -> None:
        slicer.app.aboutToQuit.connect(self._server.stop)
        cancelled = self._cancel.is_set()
        self._runtime = runtime
        self.installButton.setVisible(False)
        self._fillModels(models)
        self._end()
        self._showModel(self._modelId())
        if then is not None and not cancelled:
            then()

    def onApply(self) -> None:
        """Predict the selected segment, or run an automatic model."""
        if self._busy:
            return
        if self._tasks is None:
            self._tasks = TaskQueue(self._panel, self._tick)
        self._followTarget()
        node = self.scriptedEffect.parameterSetNode()
        if self._volume() is None or node is None or node.GetSegmentationNode() is None:
            self._say("Choose a segmentation and a source volume first.")
            return
        if self._modelId() in _INTERACTIVE and not self._hasPrompts():
            self._say("Add a point, a box or a scribble first.")
            return
        self._runTarget = self._target
        if self._runtime is None:
            self._connect(self.onApply)
            return
        model_id = self._modelId()
        details = self._details.get(model_id)
        if details is None:

            def task() -> None:
                self._server.connect_or_start(
                    self._server.executable or find_medmlx(self._home), self._cancel
                )
                found = McpHttpClient(self._server.endpoint).describe(model_id)
                self._post(lambda: self._described(found))

            self._work("Checking the model", task)
            return
        self.statusLabel.toolTip = ""
        try:
            if model_id in _INTERACTIVE:
                self._predict(details, node)
            else:
                self._segment(details, node)
        except MedMLXError as error:
            self._say(str(error))
        except Exception:  # shown to the user with the traceback
            self._failed("The input could not be prepared.", traceback.format_exc(), False)

    def _described(self, details: ModelDetails) -> None:
        self._details[details.id] = details
        if self._cancel.is_set():
            self._end("Cancelled.")
            return
        self._end()
        self.onApply()

    def _request(self, details: ModelDetails, volume: slicer.vtkMRMLScalarVolumeNode) -> RunRequest:
        """A run of ``details`` on the one source volume of the editor."""
        option = next((o for o in details.options if len(o.images) == 1), None)
        if option is None or details.parameters:
            raise MedMLXError(f"{details.label} needs more inputs. Run it in the MedMLX module.")
        return RunRequest(
            details=details,
            option=option,
            volumes={option.images[0].key: volume},
            controls=self.controls.values(),
        )

    def _prepare(self, request: RunRequest) -> PreparedRun:
        runtime = self._runtime
        return self._logic.prepareRun(
            request,
            server_root=Path(runtime.root) if runtime and runtime.root else None,
            restrict_paths=runtime is not None and runtime.restrict_paths,
        )

    # ------------------------------------------------------------------ interactive

    def _predict(self, details: ModelDetails, node: slicer.vtkMRMLSegmentEditorNode) -> None:
        """Send the prompts to the live session, opening it on the first call."""
        volume, segmentation = node.GetSourceVolumeNode(), node.GetSegmentationNode()
        if volume is None or segmentation is None:
            return
        kind = guide_for(details.id).interactive_kind
        prompts = self._markups.collect(volume, kind)
        prepared = self._prepared
        if prepared is None:
            request = self._request(details, volume)
            request.live = True
            prepared = self._prepared = self._prepare(request)
            self.scribbles.forget_files()
            self._initialMask = None
        segment_id = self._selectSegment(node, segmentation)
        target = self._runTarget = self._target
        if kind == "nninteractive":
            if self._initialMask is None:
                self._initialMask = self._exportSegment(prepared, volume, segmentation, segment_id)
            prompts = replace(
                prompts,
                scribbles=self.scribbles.export(volume, prepared.folder),
                initial_mask=self._initialMask,
            )
        self._markups.stop_placing()
        session = self._session
        if session is None:
            session = self._session = self._logic.liveSession(self._server.endpoint, prepared)

        def task() -> None:
            self._server.connect_or_start(
                self._server.executable or find_medmlx(self._home), self._cancel
            )
            if not session.is_open:
                session.open(self._cancel, self._status)
            result = session.predict(prompts, self._cancel, self._status)
            if self._cancel.is_set():
                raise MedMLXCancelledError("Cancelled")
            self._post(lambda: self._predicted(result, volume, segmentation, segment_id, target))

        self._work("Starting", task)

    def _exportSegment(
        self,
        prepared: PreparedRun,
        volume: slicer.vtkMRMLScalarVolumeNode,
        segmentation: slicer.vtkMRMLSegmentationNode,
        segment_id: str,
    ) -> str:
        """Write the segment as the model's starting mask. Empty text means start afresh."""
        if not self.refineCheck.isChecked():
            return ""
        mask = slicer.util.arrayFromSegmentBinaryLabelmap(segmentation, segment_id, volume)
        if not mask.any():
            return ""
        self._maskCount += 1
        path = prepared.folder / f"initial_{self._maskCount}.nii"
        return str(
            export_segmentation_labelmap(segmentation, volume, path, segment_ids=[segment_id])
        )

    def _predicted(
        self,
        result: JobResult,
        volume: slicer.vtkMRMLScalarVolumeNode,
        segmentation: slicer.vtkMRMLSegmentationNode,
        segment_id: str,
        target: Target,
    ) -> None:
        """Write a prediction, if the editor still shows the segment it was made for."""
        scene = slicer.mrmlScene
        if not (scene.IsNodePresent(volume) and scene.IsNodePresent(segmentation)):
            self._end("The scan or segmentation was removed during the prediction.")
            return
        if segmentation.GetSegmentation().GetSegmentIndex(segment_id) < 0:
            self._end("The segment was removed during the prediction.")
            return
        if not self._accepts(target):
            self._end("Cancelled.")
            return
        try:
            masks = extract_artifacts(result, self._shownModel).masks
            if not masks:
                raise MedMLXError("The model returned no mask.")
            mask = next((item for item in masks if item.is_primary), masks[0])
            labelmap = load_labelmap(Path(mask.path), volume)
            try:
                voxels = slicer.util.arrayFromVolume(labelmap)
                found = bool((voxels != 0).any())
                if found:
                    self.scriptedEffect.saveStateForUndo()
                    self.writeSegment(voxels, labelmap, segmentation, segment_id)
            finally:
                scene.RemoveNode(labelmap)
        except MedMLXError as error:
            self._end(str(error))
            return
        except Exception:  # shown to the user with the traceback
            self._failed("The mask could not be imported.", traceback.format_exc(), False)
            return
        seconds = time.monotonic() - self._started
        self._end(
            f"Updated in {seconds:.1f} s. Add prompts to refine it."
            if found
            else "The model found nothing at these prompts. Add another point or a box."
        )

    def writeSegment(
        self,
        mask: NDArray[np.generic],
        grid: slicer.vtkMRMLScalarVolumeNode,
        segmentation: slicer.vtkMRMLSegmentationNode,
        segment_id: str,
    ) -> None:
        """Replace one segment with the nonzero voxels of ``mask``, on ``grid``'s coordinates.

        The editor's masking options apply, as they do to its other effects.
        """
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", "MedMLX mask")
        try:
            slicer.util.updateVolumeFromArray(node, (mask != 0).astype(np.uint8))
            node.CopyOrientation(grid)
            node.SetAndObserveTransformNodeID(grid.GetTransformNodeID())
            logic = slicer.vtkSlicerSegmentationsModuleLogic
            image = logic.CreateOrientedImageDataFromVolumeNode(
                node, segmentation.GetParentTransformNode()
            )
            image.UnRegister(None)  # VTK hands over its own reference
            self.scriptedEffect.modifySegmentByLabelmap(
                segmentation, segment_id, image, self.scriptedEffect.ModificationModeSet
            )
        finally:
            slicer.mrmlScene.RemoveNode(node)

    def onEndSession(self) -> None:
        self._endSession()
        self._say("")
        self._refresh()

    def _endSession(self) -> None:
        """Unload the live model without blocking Slicer."""
        session, self._session = self._session, None
        prepared, self._prepared = self._prepared, None
        if session is not None:
            # Closing waits for a prediction in progress. Cancelling stops it.
            stop = session.cancel if self._busy else session.close
            threading.Thread(target=stop, daemon=True).start()
        if prepared is not None:
            shutil.rmtree(prepared.folder, ignore_errors=True)
            self.scribbles.forget_files()
            self._initialMask = None

    # ------------------------------------------------------------------ automatic

    def _segment(self, details: ModelDetails, node: slicer.vtkMRMLSegmentEditorNode) -> None:
        """Run a whole-scan model and add its structures to the segmentation."""
        volume, segmentation = node.GetSourceVolumeNode(), node.GetSegmentationNode()
        if volume is None or segmentation is None:
            return
        request = self._request(details, volume)
        request.target = segmentation
        request.replace_existing = self.replaceCheck.isChecked()
        warnings = self._logic.inputWarnings(request)
        if warnings and not slicer.util.confirmOkCancelDisplay(
            "\n\n".join(warnings) + "\n\nRun anyway?", windowTitle="MedMLX"
        ):
            return
        prepared = self._prepare(request)
        self._runDir = prepared.folder
        target = self._runTarget = self._target

        def task() -> None:
            finished = False
            try:
                self._server.connect_or_start(
                    self._server.executable or find_medmlx(self._home), self._cancel
                )
                result = self._logic.executeModel(
                    self._server.endpoint, prepared, self._cancel, self._status
                )
                finished = True
                self._post(lambda: self._segmented(prepared, result, target))
            finally:
                # The server can write files after the effect removed the folder in cleanup.
                if not finished:
                    shutil.rmtree(prepared.folder, ignore_errors=True)

        self._work("Starting", task)

    def _removeRunDir(self) -> None:
        folder, self._runDir = self._runDir, None
        if folder is not None:
            shutil.rmtree(folder, ignore_errors=True)

    def _segmented(self, prepared: PreparedRun, result: JobResult, target: Target) -> None:
        """Import a whole-scan result, if the editor still shows what it was made for."""
        try:
            if not self._accepts(target):
                self._end("Cancelled.")
                return
            self.scriptedEffect.saveStateForUndo()
            summary = self._logic.importArtifacts(prepared, result)
            self._end(summary.describe())
        except MedMLXError as error:
            self._end(str(error))
        except Exception:  # shown to the user with the traceback
            self._failed("The results could not be imported.", traceback.format_exc(), False)
        finally:
            self._removeRunDir()
