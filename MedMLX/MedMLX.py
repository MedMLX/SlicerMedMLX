"""3D Slicer module that runs MedMLX segmentation models and imports the mask."""

from __future__ import annotations

import queue
import shutil
import tempfile
import threading
import traceback
from dataclasses import dataclass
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
    DEFAULT_ENDPOINT,
    JobResult,
    LabelInfo,
    McpHttpClient,
    MedMLXCancelledError,
    MedMLXError,
    ModelInfo,
    build_run_arguments,
    color_for_label,
    label_infos,
    normalize_mcp_url,
    parse_extra_arguments,
    run_model,
    select_mask,
)

if TYPE_CHECKING:
    from slicer.ScriptedLoadableModule import ModuleParent

DEFAULT_MODELS = ("totalsegmentator", "synthseg", "siam")


@dataclass(frozen=True)
class _Event:
    """A worker-thread message handled on the Qt main thread."""

    kind: str  # "status", "models", "models_error", "done", "cancelled" or "error"
    text: str = ""
    result: JobResult | None = None
    models: tuple[ModelInfo, ...] = ()


class MedMLX(ScriptedLoadableModule):
    """Module descriptor."""

    def __init__(self, parent: ModuleParent) -> None:
        super().__init__(parent)
        self.parent.title = "MedMLX"
        self.parent.categories = ["Segmentation"]
        self.parent.dependencies = []
        self.parent.contributors = ["Joseph Sandoval (UTMB)", "Alfredo Sandoval Jr."]
        self.parent.helpText = (
            "Run MedMLX models on Apple Silicon through a local MedMLX server "
            "(medmlx serve --http --port 8766) and import the mask as a segmentation. "
            'See <a href="https://medmlx.org">medmlx.org</a>.'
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
                name = info.name if info else f"label_{value}"
                table.SetColor(value, name, red, green, blue, 1.0)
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


class MedMLXWidget(ScriptedLoadableModuleWidget):
    """Panel: pick a volume and model, run in a worker thread, import the result."""

    def __init__(self, parent: qt.QWidget | None = None) -> None:
        ScriptedLoadableModuleWidget.__init__(self, parent)
        self.logic = MedMLXLogic()
        self._events: queue.Queue[_Event] = queue.Queue()
        self._timer = qt.QTimer()
        self._cancel = threading.Event()
        self._running = False
        self._refreshing = False
        self._runDir: Path | None = None
        self._volumeId = ""
        self._modelId = ""

    def setup(self) -> None:
        """Build the panel."""
        super().setup()
        form = qt.QFormLayout()
        self.layout.addLayout(form)

        self.volumeSelector = ctk.qMRMLNodeComboBox()
        self.volumeSelector.nodeTypes = ["vtkMRMLScalarVolumeNode"]
        self.volumeSelector.noneEnabled = False
        self.volumeSelector.addEnabled = False
        self.volumeSelector.removeEnabled = False
        self.volumeSelector.setMRMLScene(slicer.mrmlScene)
        form.addRow("Input volume:", self.volumeSelector)

        modelRow = qt.QHBoxLayout()
        self.modelCombo = qt.QComboBox()
        self.modelCombo.setEditable(True)
        for model_id in DEFAULT_MODELS:
            self.modelCombo.addItem(model_id)
        self.refreshButton = qt.QPushButton("Refresh")
        self.refreshButton.toolTip = "List the models installed on the MedMLX server."
        modelRow.addWidget(self.modelCombo)
        modelRow.addWidget(self.refreshButton)
        form.addRow("Model:", modelRow)

        self.extraEdit = qt.QLineEdit()
        self.extraEdit.setPlaceholderText('Optional JSON, e.g. {"mode": "fast"}')
        self.extraEdit.toolTip = "Extra runner arguments; see 'medmlx describe MODEL'."
        form.addRow("Arguments:", self.extraEdit)

        self.outputSelector = ctk.qMRMLNodeComboBox()
        self.outputSelector.nodeTypes = ["vtkMRMLSegmentationNode"]
        self.outputSelector.noneEnabled = True
        self.outputSelector.noneDisplay = "Create new segmentation"
        self.outputSelector.addEnabled = False
        self.outputSelector.removeEnabled = False
        self.outputSelector.setMRMLScene(slicer.mrmlScene)
        form.addRow("Output:", self.outputSelector)

        serverBox = ctk.ctkCollapsibleButton()
        serverBox.text = "Server"
        serverBox.collapsed = True
        self.layout.addWidget(serverBox)
        serverForm = qt.QFormLayout(serverBox)
        self.endpointEdit = qt.QLineEdit(DEFAULT_ENDPOINT)
        serverForm.addRow("Endpoint:", self.endpointEdit)
        self.cliCheck = qt.QCheckBox("Run the medmlx command if the server is not running")
        self.cliCheck.setChecked(True)
        serverForm.addRow("Fallback:", self.cliCheck)
        self.cliEdit = qt.QLineEdit()
        self.cliEdit.setPlaceholderText("medmlx on PATH, or $MEDMLX_CLI")
        serverForm.addRow("medmlx path:", self.cliEdit)

        buttons = qt.QHBoxLayout()
        self.runButton = qt.QPushButton("Run")
        self.cancelButton = qt.QPushButton("Cancel")
        self.cancelButton.setEnabled(False)
        buttons.addWidget(self.runButton)
        buttons.addWidget(self.cancelButton)
        self.layout.addLayout(buttons)

        self.statusLabel = qt.QLabel("Idle")
        self.statusLabel.setWordWrap(True)
        self.layout.addWidget(self.statusLabel)
        self.layout.addStretch(1)

        self._timer.setInterval(100)
        self._timer.timeout.connect(self._drain)
        self.runButton.clicked.connect(self.onRun)
        self.cancelButton.clicked.connect(self.onCancel)
        self.refreshButton.clicked.connect(self.onRefresh)

    def cleanup(self) -> None:
        """Stop the worker and delete its temporary files."""
        self._cancel.set()
        self._timer.stop()
        self._removeRunDir()

    # Worker threads only put _Event objects on the queue; every MRML/Qt call is made
    # from _drain, which runs on the main thread through the QTimer.

    def onRefresh(self) -> None:
        """List installed models in a worker thread."""
        try:
            endpoint = normalize_mcp_url(self.endpointEdit.text)
        except ValueError as error:
            slicer.util.errorDisplay(str(error), windowTitle="MedMLX")
            return
        self._refreshing = True
        self.refreshButton.setEnabled(False)
        self.statusLabel.setText("Listing models...")
        self._timer.start()

        def work() -> None:
            try:
                models = McpHttpClient(endpoint).list_models()
            except MedMLXError as error:
                self._events.put(_Event("models_error", str(error)))
            else:
                self._events.put(_Event("models", models=tuple(models)))

        threading.Thread(target=work, daemon=True).start()

    def onRun(self) -> None:
        """Export the volume and start a run in a worker thread."""
        if self._running:
            return
        volume = cast("slicer.vtkMRMLScalarVolumeNode | None", self.volumeSelector.currentNode())
        model_id = self.modelCombo.currentText.strip()
        if volume is None or not model_id:
            slicer.util.errorDisplay("Select an input volume and a model.", windowTitle="MedMLX")
            return
        try:
            endpoint = normalize_mcp_url(self.endpointEdit.text)
            extra = parse_extra_arguments(self.extraEdit.text)
        except ValueError as error:
            slicer.util.errorDisplay(str(error), windowTitle="MedMLX")
            return

        run_dir = Path(tempfile.mkdtemp(prefix="medmlx-", dir=slicer.app.temporaryPath))
        try:
            self.logic.exportVolume(volume, run_dir / "input.nii.gz")
        except MedMLXError as error:
            shutil.rmtree(run_dir, ignore_errors=True)
            slicer.util.errorDisplay(str(error), windowTitle="MedMLX")
            return
        arguments = build_run_arguments(
            str(run_dir / "input.nii.gz"), str(run_dir / "output"), extra
        )
        use_cli, cli_path = self.cliCheck.isChecked(), self.cliEdit.text

        self._runDir = run_dir
        self._volumeId = volume.GetID()
        self._modelId = model_id
        self._cancel = threading.Event()
        cancel = self._cancel
        self._setRunning(True, f"Starting {model_id}...")
        self._timer.start()

        def status(text: str) -> None:
            self._events.put(_Event("status", text))

        def work() -> None:
            try:
                result = run_model(
                    endpoint,
                    model_id,
                    arguments,
                    cancel,
                    status,
                    cli_fallback=use_cli,
                    cli_executable=cli_path,
                )
            except MedMLXCancelledError:
                self._events.put(_Event("cancelled", "Cancelled."))
            except MedMLXError as error:
                self._events.put(_Event("error", str(error)))
            except Exception:  # shown to the user, never swallowed
                self._events.put(_Event("error", traceback.format_exc()))
            else:
                self._events.put(_Event("done", result=result))

        threading.Thread(target=work, daemon=True).start()

    def onCancel(self) -> None:
        """Ask the worker to cancel the job."""
        self._cancel.set()
        self.cancelButton.setEnabled(False)
        self.statusLabel.setText("Cancelling...")

    def _setRunning(self, running: bool, text: str) -> None:
        self._running = running
        self.runButton.setEnabled(not running)
        self.cancelButton.setEnabled(running)
        self.statusLabel.setText(text)

    def _removeRunDir(self) -> None:
        if self._runDir is not None:
            shutil.rmtree(self._runDir, ignore_errors=True)
            self._runDir = None

    def _drain(self) -> None:
        while True:
            try:
                event = self._events.get_nowait()
            except queue.Empty:
                break
            self._handle(event)
        if not self._running and not self._refreshing:
            self._timer.stop()

    def _handle(self, event: _Event) -> None:
        if event.kind == "status":
            self.statusLabel.setText(event.text)
        elif event.kind == "models":
            self._refreshing = False
            self.refreshButton.setEnabled(True)
            current = self.modelCombo.currentText
            self.modelCombo.clear()
            for model in event.models:
                self.modelCombo.addItem(model.id)
            self.modelCombo.setCurrentText(current)
            self.statusLabel.setText(f"{len(event.models)} models installed.")
        elif event.kind == "models_error":
            self._refreshing = False
            self.refreshButton.setEnabled(True)
            self.statusLabel.setText(f"Could not list models: {event.text}")
        elif event.kind == "done" and event.result is not None:
            self._finish(event.result)
        else:  # "cancelled" or "error"
            self._removeRunDir()
            self._setRunning(False, event.text.splitlines()[0] if event.text else "Failed.")
            if event.kind == "error":
                slicer.util.errorDisplay(event.text, windowTitle="MedMLX")

    def _finish(self, result: JobResult) -> None:
        try:
            volume = slicer.mrmlScene.GetNodeByID(self._volumeId)
            if volume is None:
                raise MedMLXError("The input volume was removed while the model was running.")
            role, mask_path = select_mask(result)
            segmentation = self.logic.importMask(
                Path(mask_path),
                label_infos(result, role),
                volume,
                cast("slicer.vtkMRMLSegmentationNode | None", self.outputSelector.currentNode()),
                f"{volume.GetName()}_{self._modelId}",
            )
            self.outputSelector.setCurrentNode(segmentation)
            count = segmentation.GetSegmentation().GetNumberOfSegments()
            self._setRunning(False, f"Done via {result.transport}: {count} segments.")
        except MedMLXError as error:
            self._setRunning(False, "Import failed.")
            slicer.util.errorDisplay(str(error), windowTitle="MedMLX")
        finally:
            self._removeRunDir()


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
