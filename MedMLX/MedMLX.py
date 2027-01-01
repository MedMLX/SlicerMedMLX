"""3D Slicer module that installs MedMLX, runs its models and imports what they produce.

``MedMLXLogic`` exports, runs and imports without any widget. ``MedMLXWidget`` is the panel.
"""

from __future__ import annotations

import json
import queue
import shutil
import tempfile
import threading
import time
import traceback
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import ctk
import numpy as np
import qt
import slicer

# Import the module, not its classes: unittest would also collect an imported test base class.
import slicer.ScriptedLoadableModule as _slm
import vtk

from MedMLXLib.client import (
    InputOption,
    JobResult,
    LabelInfo,
    MaskArtifact,
    McpHttpClient,
    MedMLXCancelledError,
    MedMLXError,
    ModelDetails,
    ModelInfo,
    ModelReadinessInfo,
    RunArtifacts,
    RuntimeInfo,
    SessionInfo,
    build_run_arguments,
    color_for_label,
    extract_artifacts,
    matches_acquisition,
    parse_extra_arguments,
    parse_model_details,
    parse_text_value,
    run_model,
)
from MedMLXLib.colors import anatomical_color, terminology_for_label
from MedMLXLib.install import (
    INSTALL_STEPS,
    PACKAGE_SPEC,
    Installer,
    default_home,
    executable_version,
    find_medmlx,
    free_disk_bytes,
    installed_version,
    is_compatible_version,
    latest_version,
    memory_bytes,
    platform_problem,
    version_key,
)
from MedMLXLib.interactive import (
    InteractiveSession,
    PromptMarkups,
    Prompts,
    after_close,
    close_active_session,
    current_frame,
    prompt_arguments,
)
from MedMLXLib.models import (
    MODALITY_FILTERS,
    TASK_CATEGORIES,
    ControlField,
    ModelGuide,
    filter_models,
    guide_for,
    serialize_control_values,
)
from MedMLXLib.server import shared_server, staging_parent
from MedMLXLib.slicer_io import (
    ImportSummary,
    check_pet_suv,
    export_prompt_mask,
    export_segmentation_labelmap,
    export_volume,
    import_all_artifacts,
    import_mask,
    import_table,
    is_single_slice_volume,
    roi_ijk_bounds,
    segment_names,
    source_slices_reversed,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from slicer.ScriptedLoadableModule import ModuleParent

    from MedMLXLib.client import Status

DEFAULT_MODEL = "totalsegmentator"
_OPTIONS_PLACEHOLDER = "Optional JSON"
_OPTIONS_TOOLTIP = "Extra model arguments as JSON, listed in the model's documentation"
# Arguments that already describe the object, so Markups prompts are not needed.
_PROMPT_ARGUMENTS = frozenset(
    {"prompts", "points_voxels", "points_xy_pixels", "box_xyxy_pixels", "prompt_mask_path"}
)
# Settings most runs leave alone. They sit under Advanced options.
_ADVANCED_CONTROLS = frozenset(
    {"precision", "checkpoint_name", "do_autozoom", "resample_raw_input"}
)


def _tilde_path(path: Path) -> str:
    try:
        return f"~/{path.relative_to(Path.home())}"
    except ValueError:
        return str(path)


INSTALL_DOWNLOAD_GB = 1  # uv, Python, medmlx and its runtimes
INSTALL_FREE_GB = 10  # install plus room for the first model weights
_ACTION = "#ae2038"
_ACTION_HOVER = "#c32943"
_GREEN = "#34c759"
_AMBER = "#ff9f0a"
_RED = "#ff453a"
_SETTINGS = "MedMLX"
_LABEL_WIDTH = 72


class MedMLX(_slm.ScriptedLoadableModule):
    """Module descriptor."""

    def __init__(self, parent: ModuleParent) -> None:
        super().__init__(parent)
        self.parent.title = "MedMLX"
        self.parent.categories = ["Segmentation"]
        self.parent.dependencies = []
        self.parent.contributors = ["Joseph Sandoval (UTMB)", "Alfredo Sandoval Jr."]
        self.parent.helpText = (
            "Segment, register and measure medical images with MedMLX models. "
            'See <a href="https://medmlx.org">medmlx.org</a>.'
        )
        self.parent.acknowledgementText = (
            "Sandoval J, Sandoval A Jr, Saleem A. MedMLX: On-Device Medical Imaging AI for "
            "Apple Silicon. medRxiv. 2026. doi:10.64898/2026.10.28.26366762"
        )


# ---------------------------------------------------------------------- logic


@dataclass
class RunRequest:
    """Everything that defines one run, in scene nodes and plain values."""

    details: ModelDetails
    option: InputOption
    volumes: dict[str, slicer.vtkMRMLScalarVolumeNode]
    """Input volumes by image slot key."""
    controls: dict[str, object] = field(default_factory=lambda: {})
    parameters: dict[str, object] = field(default_factory=lambda: {})
    options_text: str = ""
    mirroring: bool = False
    masks: dict[str, slicer.vtkMRMLSegmentationNode] = field(default_factory=lambda: {})
    """Existing segmentations by optional slot key, such as ``initial_mask_path``."""
    channels: list[slicer.vtkMRMLScalarVolumeNode] = field(default_factory=lambda: [])
    """Further channels of a local nnU-Net model, in the order of its ``dataset.json``."""
    roi: slicer.vtkMRMLMarkupsROINode | None = None
    prompts: Prompts | None = None
    target: slicer.vtkMRMLSegmentationNode | None = None
    replace_existing: bool = False
    live: bool = False
    """Prepare the image for a live session. Its prompts come later."""


@dataclass
class PreparedRun:
    """Exported inputs and runner arguments. ``folder`` is temporary and the caller's to delete."""

    details: ModelDetails
    arguments: dict[str, object]
    folder: Path
    reference: slicer.vtkMRMLScalarVolumeNode
    references: dict[str, slicer.vtkMRMLScalarVolumeNode]
    image_keys: frozenset[str]
    target: slicer.vtkMRMLSegmentationNode | None = None
    replace_existing: bool = False
    mask_labels: dict[int, LabelInfo] = field(default_factory=lambda: {})
    crop: tuple[tuple[int, int], tuple[int, int], tuple[int, int]] | None = None


@dataclass
class PromptedObject:
    """The segments that hold one prompted object. Each prediction replaces them."""

    number: int = 1
    node: slicer.vtkMRMLSegmentationNode | None = None
    segment_ids: tuple[str, ...] = ()


def _uses_image_file(details: ModelDetails, volume: slicer.vtkMRMLScalarVolumeNode) -> bool:
    """Whether to send a PNG or JPEG. A CT slice stays NIfTI, which keeps its HU values."""
    guide = guide_for(details.id)
    if guide.requires_2d:
        return True
    if not guide.supports_2d or not is_single_slice_volume(volume):
        return False
    dtype = str(slicer.util.arrayFromVolume(volume).dtype)
    return dtype == "uint8" or (dtype == "uint16" and guide.export_2d_format == "png")


class MedMLXLogic(_slm.ScriptedLoadableModuleLogic):
    """Export, run and import, for the panel, the Segment Editor effect and scripts."""

    _DEFAULTS = (
        ("Category", "all"),
        ("Modality", "all"),
        ("ShowAll", "false"),
        ("ReplaceExisting", "false"),
    )

    def setDefaultParameters(self, node: slicer.vtkMRMLScriptedModuleNode) -> None:
        """Fill in settings that a new scene does not have yet."""
        for name, value in self._DEFAULTS:
            if not node.GetParameter(name):
                node.SetParameter(name, value)

    @staticmethod
    def sourceSlicesReversed(volume: slicer.vtkMRMLScalarVolumeNode) -> bool:
        """Check whether Slicer reversed a local NIfTI's K axis on load."""
        return source_slices_reversed(volume)

    @staticmethod
    def exportVolume(
        volume_node: slicer.vtkMRMLScalarVolumeNode,
        path: Path,
        *,
        reverse_slices: bool = False,
        roi_node: slicer.vtkMRMLMarkupsROINode | None = None,
        export_2d_format: str = "png",
    ) -> Path:
        """Write a NIfTI volume, a PNG or a MedSAM2 image folder. See ``export_volume``."""
        return export_volume(
            volume_node,
            path,
            reverse_slices=reverse_slices,
            roi_node=roi_node,
            export_2d_format=export_2d_format,
        )

    @staticmethod
    def importMask(
        mask_path: Path,
        labels: Mapping[int, LabelInfo],
        reference_volume: slicer.vtkMRMLScalarVolumeNode,
        target: slicer.vtkMRMLSegmentationNode | None,
        name: str,
        *,
        replace_existing: bool = False,
        is_npy_instances: bool = False,
        is_npz_masks: bool = False,
        model_id: str = "",
    ) -> slicer.vtkMRMLSegmentationNode:
        """Import a mask as named, colored segments. See ``import_mask``."""
        return import_mask(
            mask_path,
            labels,
            reference_volume,
            target,
            name,
            replace_existing=replace_existing,
            is_npy_instances=is_npy_instances,
            is_npz_masks=is_npz_masks,
            model_id=model_id,
        )

    # ------------------------------------------------------------------ prepare

    @staticmethod
    def inputWarnings(request: RunRequest) -> list[str]:
        """Problems the user may accept, such as PET that does not look like SUV."""
        warnings = (
            check_pet_suv(volume, request.details.id, key)
            for key, volume in request.volumes.items()
        )
        return [warning for warning in warnings if warning]

    @staticmethod
    def _checkInputs(request: RunRequest) -> None:
        details = request.details
        volumes = [*request.volumes.values(), *request.channels]
        for slot in request.option.images:
            if slot.key not in request.volumes:
                raise MedMLXError(f"Choose a volume for {slot.title}.")
        if len({volume.GetID() for volume in volumes}) < len(volumes):
            raise MedMLXError("Choose a different volume for each input.")
        # Export writes local coordinates, so different parents would misalign channels.
        # Registration and scan comparison read each scan on its own grid.
        separate = details.task == "correspondence" or details.id == "compare-scans"
        if not separate and len({volume.GetTransformNodeID() or "" for volume in volumes}) > 1:
            raise MedMLXError(
                "The input volumes have different parent transforms. Harden the transform on "
                "each volume in the Transforms module, then run again."
            )

    def _arguments(self, request: RunRequest, *, is_2d: bool) -> dict[str, object]:
        """Runner options: model defaults, then the panel's controls, then the JSON field."""
        details = request.details
        guide = guide_for(details.id)
        try:
            extra = {
                **guide.arguments,
                **serialize_control_values(guide, request.controls, is_2d=is_2d),
                **details.run_options(request.options_text, mirroring=request.mirroring),
            }
        except ValueError as error:
            raise MedMLXError(str(error)) from error
        for control in guide.controls:
            folder = extra.get(control.name)
            if control.kind == "dir" and not (
                isinstance(folder, str) and Path(folder).expanduser().is_dir()
            ):
                raise MedMLXError(f"Choose the {control.label.lower()} folder.")
        return extra

    def prepareRun(
        self,
        request: RunRequest,
        *,
        server_root: Path | None = None,
        restrict_paths: bool = False,
    ) -> PreparedRun:
        """Export the inputs to a new temporary folder and build the runner arguments.

        ``server_root`` and ``restrict_paths`` come from ``runtime_info``. A server that
        refuses paths outside its root gets the folder inside it.
        """
        self._checkInputs(request)
        details, volumes = request.details, request.volumes
        guide = guide_for(details.id)
        kind = guide.interactive_kind
        first = next(iter(volumes.values()))
        is_2d = _uses_image_file(details, first)
        extra = self._arguments(request, is_2d=is_2d)
        # Results lie on the scan that stays in place.
        reference = volumes.get("fixed_path") or volumes.get("followup_path") or first

        crop = None
        if request.roi is not None and not is_2d:
            crop = roi_ijk_bounds(first, request.roi)
        roi = None if is_2d else request.roi
        prompts = request.prompts
        if prompts is not None and not prompts.empty and not request.live:
            extra.update(prompt_arguments(kind, prompts.within(crop) if crop else prompts))
        elif kind in ("nninteractive", "medsam2") and not request.live:
            given = {*extra, *request.masks}
            if not given & _PROMPT_ARGUMENTS:
                raise MedMLXError("Add a point or a box first.")

        parent = staging_parent(Path(slicer.app.temporaryPath), server_root, restrict_paths)
        folder = Path(tempfile.mkdtemp(prefix="medmlx-", dir=parent))
        try:
            # nnU-Net predictions depend on slice order, and MRSegmentator is an nnU-Net.
            # Keep all channels together.
            is_nnunet = details.id in ("nnunet", "mrsegmentator") or details.id.startswith(
                "nnunet-"
            )
            everything = [*volumes.values(), *request.channels]
            reverse = is_nnunet and all(source_slices_reversed(node) for node in everything)

            def export(node: slicer.vtkMRMLScalarVolumeNode, name: str) -> str:
                # The server reads these files once, so gzip would block Slicer for nothing.
                suffix = ".nii"
                if is_2d:
                    suffix = "" if guide.export_2d_format == "jpeg_dir" else ".png"
                written = export_volume(
                    node,
                    folder / f"{name}{suffix}",
                    reverse_slices=reverse,
                    roi_node=roi,
                    export_2d_format=guide.export_2d_format,
                )
                return str(written)

            images = {key: export(node, key.replace(".", "_")) for key, node in volumes.items()}
            mask_files: dict[str, str] = {}
            mask_labels: dict[int, LabelInfo] = {}
            # MedSAM2 needs the slice of a mask prompt, counted from the corner of a crop.
            start = crop[2][0] if crop else 0
            if kind == "medsam2" and "prompt_mask_path" in extra and prompts is not None:
                extra.setdefault("frame_index", prompts.frame_index - start)
            for key, mask in request.masks.items():
                path = folder / f"{key}.nii"
                mask_files[key] = str(path)
                if key == "prompt_mask_path":
                    given = extra.get("frame_index")
                    frame = given + start if isinstance(given, int) else None
                    if frame is None and prompts is not None:
                        frame = prompts.frame_index
                    found = export_prompt_mask(mask, first, path, frame=frame, roi_node=roi)
                    extra.setdefault("frame_index", found)
                    continue
                owner = volumes.get("moving_path") if key.startswith("moving_") else None
                names = dict.fromkeys(segment_names(mask).values())
                values = {name: value for value, name in enumerate(names, start=1)}
                export_segmentation_labelmap(
                    mask, owner or first, path, label_values=values, roi_node=roi
                )
                mask_labels = {
                    value: LabelInfo(
                        value, name, anatomical_color(name, value), terminology_for_label(name)
                    )
                    for name, value in values.items()
                }
                if details.id == "measure":
                    extra.setdefault("labels", {str(v): n for n, v in values.items()})
            # Measuring an existing mask changes which other arguments are valid.
            arguments = build_run_arguments(
                request.option,
                {**images, **mask_files},
                str(folder / "output"),
                request.parameters,
                extra,
            )
            arguments.update(mask_files)
            if request.channels:
                more = [export(n, f"channel_{i}") for i, n in enumerate(request.channels, 1)]
                arguments["image_paths"] = [arguments.pop("image_path"), *more]
            if kind == "vista3d" and {"classes", "points"} & arguments.keys():
                arguments.pop("modality", None)  # it selects the all-classes set only
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return PreparedRun(
            details,
            arguments,
            folder,
            reference,
            {key.removesuffix("_path"): node for key, node in volumes.items()},
            frozenset({slot.key.split(".", 1)[0] for slot in request.option.images})
            | frozenset(request.masks),
            request.target,
            request.replace_existing,
            mask_labels,
            crop,
        )

    # ------------------------------------------------------------------ run

    @staticmethod
    def executeModel(
        endpoint: str,
        prepared: PreparedRun,
        cancel: threading.Event | None = None,
        on_status: Status | None = None,
    ) -> JobResult:
        """Check the arguments, run the model and wait. Use a worker thread in the GUI."""
        status: Status = on_status or (lambda _text, _fraction: None)
        close_active_session()  # MedMLX runs one model at a time
        status("Checking inputs", None)
        model_id = prepared.details.id
        check = McpHttpClient(endpoint).check_run(model_id, prepared.arguments)
        if check.run_ready is False:
            raise MedMLXError(check.reason or "MedMLX cannot run this model with these inputs.")
        stop = cancel or threading.Event()
        return after_close(
            lambda: run_model(endpoint, model_id, prepared.arguments, stop, status), stop
        )

    @staticmethod
    def liveSession(endpoint: str, prepared: PreparedRun) -> InteractiveSession:
        """A session for the prepared image. Call its ``open`` from a worker thread."""
        arguments = dict(prepared.arguments)
        output_dir = str(arguments.pop("output_dir"))
        image = {key: arguments.pop(key) for key in prepared.image_keys if key in arguments}
        if not {"classes", "points"} & arguments.keys():
            arguments.pop("modality", None)  # prompts replace the all-classes set
        return InteractiveSession(
            McpHttpClient(endpoint),
            prepared.details.id,
            guide_for(prepared.details.id).interactive_kind,
            image,
            output_dir,
            arguments,
        )

    # ------------------------------------------------------------------ import

    def importArtifacts(
        self,
        prepared: PreparedRun,
        result: JobResult,
        *,
        target: slicer.vtkMRMLSegmentationNode | None = None,
    ) -> ImportSummary:
        """Import every mask, volume, transform, table and detection that the run wrote."""
        volume = prepared.reference
        destination = target or prepared.target
        if not slicer.mrmlScene.IsNodePresent(volume):
            raise MedMLXError("The input volume was removed while the model was running.")
        if destination is not None and not slicer.mrmlScene.IsNodePresent(destination):
            raise MedMLXError("The output segmentation was removed during the run.")
        artifacts = extract_artifacts(result, prepared.details.id)
        masks = list(artifacts.masks)
        instances = [mask for mask in masks if mask.is_npy_instances]
        if instances:  # the union mask repeats the same objects without separating them
            others = [m for m in masks if not m.is_npy_instances and m.role != "union_mask"]
            masks = [
                replace(instances[0], is_primary=True),
                *(replace(mask, is_primary=False) for mask in others),
            ]
        # A warped mask keeps the names of the segments it came from.
        masks = [
            replace(mask, labels=prepared.mask_labels)
            if mask.role == "warped_segmentation" and not mask.labels
            else mask
            for mask in masks
        ]
        return import_all_artifacts(
            replace(artifacts, masks=tuple(masks)),
            volume,
            destination,
            f"{volume.GetName()} {prepared.details.label}",
            replace_existing=prepared.replace_existing,
            references=prepared.references,
            model_id=prepared.details.id,
        )

    def importPrediction(
        self, prepared: PreparedRun, result: JobResult, current: PromptedObject
    ) -> ImportSummary:
        """Import a prompted object and remove its previous version."""
        target = current.node
        if target is not None and not slicer.mrmlScene.IsNodePresent(target):
            target, current.segment_ids = None, ()
        target = target or prepared.target
        before = set(segment_names(target)) if target else set[str]()
        # Only the first object replaces earlier results. Later ones must not remove it.
        replacing = prepared.replace_existing and current.number == 1
        summary = self.importArtifacts(
            replace(prepared, replace_existing=replacing), result, target=target
        )
        node = summary.segmentation
        if target is not None:
            for segment_id in segment_names(target).keys() & set(current.segment_ids):
                target.GetSegmentation().RemoveSegment(segment_id)
        if node is None:
            current.segment_ids = ()
            return summary
        added = [item for item in segment_names(node).items() if item[0] not in before]
        if len(added) == 1 and added[0][1].startswith(
            ("target", "object", "interactive", "label_")
        ):
            segment = node.GetSegmentation().GetSegment(added[0][0])
            segment.SetName(f"object_{current.number}")
            segment.SetColor(*color_for_label(current.number))
        current.node, current.segment_ids = node, tuple(segment_id for segment_id, _ in added)
        return summary


# ---------------------------------------------------------------------- widgets


class TaskQueue:
    """Run tasks on worker threads and their Qt and MRML follow-ups on the main thread."""

    def __init__(self, parent: qt.QObject, on_tick: Callable[[], None] | None = None) -> None:
        self._calls: queue.Queue[Callable[[], None]] = queue.Queue()
        self._on_tick = on_tick
        self._timer = qt.QTimer(parent)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    def post(self, call: Callable[[], None]) -> None:
        """Queue ``call`` for the main thread. Worker threads never touch Qt or MRML."""
        self._calls.put(call)

    def run(
        self,
        task: Callable[[], None],
        failed: Callable[[str, str, bool], None],
        cancel: threading.Event,
    ) -> None:
        """Start ``task``. ``failed`` gets a summary, details and whether it was cancelled."""

        def body() -> None:
            try:
                task()
            except MedMLXError as error:
                text = str(error)
                if isinstance(error, MedMLXCancelledError) or cancel.is_set():
                    self.post(lambda: failed("Cancelled.", "", True))
                else:
                    self.post(lambda: failed(text.splitlines()[0], text, False))
            except Exception:  # shown to the user with the traceback, never swallowed
                detail = traceback.format_exc()
                self.post(lambda: failed("Something went wrong.", detail, False))

        threading.Thread(target=body, daemon=True).start()

    def _tick(self) -> None:
        while True:
            try:
                call = self._calls.get_nowait()
            except queue.Empty:
                break
            call()
        if self._on_tick is not None:
            self._on_tick()

    def stop(self) -> None:
        self._timer.stop()


def _is_dark() -> bool:
    return slicer.app.palette().color(qt.QPalette.Window).lightness() < 128


def _muted() -> str:
    return "#a1a1a6" if _is_dark() else "#6e6e73"


def _tinted(color: str, text: str) -> str:
    return f'<span style="color:{color}">{text}</span>'


def _format_seconds(seconds: float) -> str:
    whole = int(seconds)
    return f"{whole // 60}:{whole % 60:02d}"


def _form() -> qt.QFormLayout:
    form = qt.QFormLayout()
    form.setHorizontalSpacing(10)
    form.setVerticalSpacing(8)
    form.setFieldGrowthPolicy(qt.QFormLayout.AllNonFixedFieldsGrow)
    return form


def _form_label(text: str) -> qt.QLabel:
    """A row label of fixed width, so the fields of every form in the card line up."""
    label = qt.QLabel(text)
    label.setMinimumWidth(_LABEL_WIDTH)
    return label


def node_selector(
    *node_types: str, none_text: str = "", tooltip: str = ""
) -> slicer.qMRMLNodeComboBox:
    """A scene node menu. ``none_text`` adds an empty choice."""
    selector = slicer.qMRMLNodeComboBox()
    selector.nodeTypes = list(node_types)
    selector.noneEnabled = bool(none_text)
    if none_text:
        selector.noneDisplay = none_text
    selector.addEnabled = False
    selector.removeEnabled = False
    selector.renameEnabled = False
    selector.setMRMLScene(slicer.mrmlScene)
    selector.toolTip = tooltip
    return selector


@dataclass
class _Row:
    control: ControlField
    label: qt.QLabel
    widget: qt.QWidget
    get: Callable[[], object]
    set: Callable[[object], None]


class ControlForm:
    """Form rows for a model's settings, built from its :class:`ModelGuide`."""

    def __init__(self, on_change: Callable[[], None]) -> None:
        self.widget = qt.QWidget()
        self._form = _form()
        self._form.setContentsMargins(0, 0, 0, 0)
        self.widget.setLayout(self._form)
        self._on_change = on_change
        self._rows: list[_Row] = []
        self._building = False

    def build(self, controls: Sequence[ControlField], values: Mapping[str, object]) -> None:
        """Replace the rows, keeping ``values`` from an earlier visit to the model."""
        self._building = True
        while self._form.rowCount() > 0:
            self._form.removeRow(0)
        self._rows = []
        for control in controls:
            row = self._row(control)
            row.widget.toolTip = control.tooltip
            if isinstance(row.widget, qt.QCheckBox):
                row.label.setText("")
            self._form.addRow(row.label, row.widget)
            initial = values.get(control.name, control.default)
            if initial is not None:
                row.set(initial)
            self._rows.append(row)
        self._building = False
        self.widget.setVisible(bool(self._rows))
        self._show_dependents()

    def _changed(self, *_args: object) -> None:
        if not self._building:
            self._show_dependents()
            self._on_change()

    def _row(self, control: ControlField) -> _Row:
        label = _form_label(control.label)
        if control.kind in ("choice", "editable_choice"):
            combo = qt.QComboBox()
            combo.setSizeAdjustPolicy(qt.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(10)
            editable = control.kind == "editable_choice"
            combo.setEditable(editable)
            for choice in control.choices:
                combo.addItem(choice or "None", choice)

            def choose(value: object) -> None:
                index = combo.findData(value)
                if index >= 0:
                    combo.setCurrentIndex(index)
                elif editable:
                    combo.setEditText(str(value))

            def chosen() -> object:
                return combo.currentText if editable else combo.itemData(combo.currentIndex)

            combo.currentTextChanged.connect(self._changed)
            return _Row(control, label, combo, chosen, choose)
        if control.kind == "bool":
            check = qt.QCheckBox(control.label)
            check.toggled.connect(self._changed)
            return _Row(
                control, label, check, check.isChecked, lambda value: check.setChecked(bool(value))
            )
        if control.kind in ("float", "optional_float"):
            spin = qt.QDoubleSpinBox()
            optional = control.kind == "optional_float"
            spin.setRange(0.0, 1000.0 if optional else 1.0)
            spin.setSingleStep(1.0 if optional else 0.05)
            spin.setDecimals(2)
            if optional:
                spin.setSpecialValueText("Not set")  # shown at the minimum
            spin.valueChanged.connect(self._changed)
            return _Row(
                control,
                label,
                spin,
                lambda: None if optional and spin.value == 0 else spin.value,
                lambda value: spin.setValue(float(str(value))),
            )
        if control.kind == "dir":
            path = ctk.ctkPathLineEdit()
            path.filters = ctk.ctkPathLineEdit.Dirs
            path.currentPathChanged.connect(self._changed)
            return _Row(
                control,
                label,
                path,
                lambda: path.currentPath,
                lambda value: path.setCurrentPath(str(Path(str(value)).expanduser())),
            )
        edit = qt.QLineEdit()
        edit.setPlaceholderText(control.placeholder or "Optional")
        edit.textChanged.connect(self._changed)
        return _Row(control, label, edit, lambda: edit.text, lambda value: edit.setText(str(value)))

    def values(self) -> dict[str, object]:
        return {row.control.name: row.get() for row in self._rows}

    def _show_dependents(self) -> None:
        values = self.values()
        for row in self._rows:
            if row.control.depends_on is not None:
                name, expected = row.control.depends_on
                shown = values.get(name) == expected
                row.label.setVisible(shown)
                row.widget.setVisible(shown)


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

_CHECK = "\u2713"
# Work that uses the model card's progress bar, status line and Cancel button.
_MODEL_WORK = frozenset({"run", "session", "predict", "download"})


class MedMLXWidget(_slm.ScriptedLoadableModuleWidget, slicer.util.VTKObservationMixin):
    """Panel: install MedMLX once, then pick a model and volumes, run it and see the results."""

    def __init__(self, parent: qt.QWidget | None = None) -> None:
        _slm.ScriptedLoadableModuleWidget.__init__(self, parent)
        slicer.util.VTKObservationMixin.__init__(self)
        self.logic = MedMLXLogic()
        self.home = default_home()
        self.server = shared_server(self.home)
        self._tasks: TaskQueue | None = None
        self._cancel = threading.Event()
        # "", "check", "install", "update", "uninstall", or one of _MODEL_WORK
        self._busy = ""
        self._models: list[ModelInfo] = []
        self._details: dict[str, ModelDetails] = {}
        self._readiness: dict[str, ModelReadinessInfo] = {}
        self._runtime: RuntimeInfo | None = None
        self._node: slicer.vtkMRMLScriptedModuleNode | None = None
        self._syncing = False
        self._inputWidgets: dict[str, slicer.qMRMLNodeComboBox] = {}
        self._maskWidgets: dict[str, slicer.qMRMLNodeComboBox] = {}
        self._channelWidgets: list[slicer.qMRMLNodeComboBox] = []
        self._paramWidgets: dict[str, qt.QLineEdit] = {}
        self._prepared: PreparedRun | None = None
        self._markups = PromptMarkups(self._onPromptsChanged)
        self._session: InteractiveSession | None = None
        self._livePrepared: PreparedRun | None = None
        self._liveVolume: slicer.vtkMRMLScalarVolumeNode | None = None
        self._object = PromptedObject()
        self._promptsDirty = False
        self._scene = 0  # counts scene closes, so late results of an old scene are dropped
        self._runStarted = 0.0
        self._runText = ""
        self._installStep = -1
        self._lastSegmentation: slicer.vtkMRMLSegmentationNode | None = None
        self._lastTable: slicer.vtkMRMLTableNode | None = None
        self._report = ""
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

        scene = slicer.mrmlScene
        self.addObserver(scene, slicer.vtkMRMLScene.StartCloseEvent, self._onSceneStartClose)
        for event in (slicer.vtkMRMLScene.EndCloseEvent, slicer.vtkMRMLScene.EndImportEvent):
            self.addObserver(scene, event, self._onSceneChanged)
        self._useParameterNode()
        self._tasks = TaskQueue(self.parent, self._tick)
        slicer.app.aboutToQuit.connect(self.server.stop)
        self._showState("checking")
        if not slicer.app.testingEnabled():  # the tests only build the panel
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

    def _buildRunCard(self) -> qt.QFrame:
        card, body = self._card("Run a model")
        body.addLayout(self._buildModelPicker())

        self.modelInfo = qt.QLabel()
        self.modelInfo.setWordWrap(True)
        self.modelInfo.setTextFormat(qt.Qt.RichText)
        self.modelInfo.setContentsMargins(_LABEL_WIDTH + 10, 0, 0, 2)
        body.addWidget(self.modelInfo)
        self.weightsRow = qt.QWidget()
        weights = qt.QHBoxLayout(self.weightsRow)
        weights.setContentsMargins(_LABEL_WIDTH + 10, 0, 0, 0)
        self.weightsLabel = qt.QLabel()
        self.weightsLabel.setTextFormat(qt.Qt.RichText)
        weights.addWidget(self.weightsLabel, 1)
        self.downloadButton = qt.QPushButton("Download weights")
        self.downloadButton.toolTip = "Download this model's weights now instead of on first run"
        self.downloadButton.clicked.connect(self.onDownload)
        weights.addWidget(self.downloadButton)
        self.weightsRow.setVisible(False)
        body.addWidget(self.weightsRow)

        # Shown only for models that take their images more than one way (MRI or CT).
        self.optionRow = qt.QWidget()
        optionForm = _form()
        optionForm.setContentsMargins(0, 0, 0, 0)
        self.optionRow.setLayout(optionForm)
        self.optionCombo = qt.QComboBox()
        self.optionCombo.currentIndexChanged.connect(self._onOptionChanged)
        optionForm.addRow(_form_label("Input"), self.optionCombo)
        self.optionRow.setVisible(False)
        body.addWidget(self.optionRow)

        self.inputsForm = _form()
        body.addLayout(self.inputsForm)
        self.channelRow = qt.QWidget()
        channels = qt.QHBoxLayout(self.channelRow)
        channels.setContentsMargins(_LABEL_WIDTH + 10, 0, 0, 0)
        self.addChannelButton = qt.QPushButton("+ Add channel")
        self.addChannelButton.toolTip = (
            "Add the model's next input, in the channel order of its dataset.json"
        )
        self.addChannelButton.clicked.connect(self._addChannel)
        channels.addWidget(self.addChannelButton)
        self.removeChannelButton = qt.QPushButton("Remove channel")
        self.removeChannelButton.clicked.connect(self._removeChannel)
        channels.addWidget(self.removeChannelButton)
        channels.addStretch(1)
        self.channelRow.setVisible(False)
        body.addWidget(self.channelRow)

        self.controls = ControlForm(self._saveControls)
        body.addWidget(self.controls.widget)
        self.promptCard = self._buildPrompts()
        body.addWidget(self.promptCard)
        body.addLayout(self._buildOutput())
        body.addWidget(self._buildOptions())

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

        self.runStatus = qt.QLabel()
        self.runStatus.setWordWrap(True)
        self.runStatus.setTextFormat(qt.Qt.RichText)
        body.addWidget(self.runStatus)
        results = qt.QHBoxLayout()
        self.show3DButton = qt.QPushButton("Show 3D")
        self.show3DButton.clicked.connect(self.onShow3D)
        self.tableButton = qt.QPushButton("Show table")
        self.tableButton.clicked.connect(self.onShowTable)
        self.reportButton = qt.QPushButton("Show report")
        self.reportButton.clicked.connect(self.onShowReport)
        for button in (self.show3DButton, self.tableButton, self.reportButton):
            button.setVisible(False)
            results.addWidget(button)
        results.addStretch(1)
        body.addLayout(results)
        return card

    def _buildModelPicker(self) -> qt.QFormLayout:
        form = _form()
        filters = qt.QHBoxLayout()
        self.categoryCombo = qt.QComboBox()
        for key, title in TASK_CATEGORIES:
            self.categoryCombo.addItem(title, key)
        self.modalityCombo = qt.QComboBox()
        for key, title in MODALITY_FILTERS:
            self.modalityCombo.addItem(title, key)
        for combo in (self.categoryCombo, self.modalityCombo):
            combo.setSizeAdjustPolicy(qt.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(8)
            combo.currentIndexChanged.connect(self._onFilterChanged)
            filters.addWidget(combo, 1)
        form.addRow(_form_label("Filter"), filters)
        self.searchEdit = qt.QLineEdit()
        self.searchEdit.setPlaceholderText("Search by name, organ or dataset")
        self.searchEdit.setClearButtonEnabled(True)
        self.searchEdit.textChanged.connect(self._onFilterChanged)
        form.addRow(_form_label("Search"), self.searchEdit)
        modelRow = qt.QHBoxLayout()
        self.modelCombo = qt.QComboBox()
        self.modelCombo.setSizeAdjustPolicy(qt.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.modelCombo.setMinimumContentsLength(12)
        self.modelCombo.currentIndexChanged.connect(self._onModelChanged)
        modelRow.addWidget(self.modelCombo, 1)
        self.showAllCheck = qt.QCheckBox("All")
        self.showAllCheck.toolTip = "Also list replaced and animal models"
        self.showAllCheck.toggled.connect(self._onFilterChanged)
        modelRow.addWidget(self.showAllCheck)
        form.addRow(_form_label("Model"), modelRow)
        return form

    def _buildPrompts(self) -> qt.QFrame:
        frame = qt.QFrame()
        frame.setObjectName("medmlxCard")
        body = qt.QVBoxLayout(frame)
        body.setContentsMargins(10, 8, 10, 10)
        body.setSpacing(8)
        self.promptStatus = qt.QLabel()
        self.promptStatus.setWordWrap(True)
        self.promptStatus.setTextFormat(qt.Qt.RichText)
        body.addWidget(self.promptStatus)

        tools = qt.QHBoxLayout()
        self.includeButton = qt.QPushButton("+ Point")
        self.includeButton.toolTip = "Click inside the object. Right-click to stop."
        self.includeButton.clicked.connect(self._placeInclude)
        self.excludeButton = qt.QPushButton("\u2212 Point")
        self.excludeButton.toolTip = "Click on voxels to leave out. Right-click to stop."
        self.excludeButton.clicked.connect(self._placeExclude)
        self.boxButton = qt.QPushButton("Box ROI")
        self.boxButton.toolTip = "Click two opposite corners around the object in the red view"
        self.boxButton.clicked.connect(self._placeBox)
        self.frameButton = qt.QPushButton("Use current slice")
        self.frameButton.toolTip = "Prompt on the slice that the red view shows"
        self.frameButton.clicked.connect(self._pinFrame)
        for button in (self.includeButton, self.excludeButton, self.boxButton, self.frameButton):
            tools.addWidget(button)
        body.addLayout(tools)

        live = qt.QHBoxLayout()
        self.liveButton = qt.QPushButton("Start live session")
        self.liveButton.toolTip = "Keep the model loaded, so each new prompt only runs a prediction"
        self.liveButton.clicked.connect(self.onToggleSession)
        live.addWidget(self.liveButton)
        self.resetButton = qt.QPushButton("Reset prompts")
        self.resetButton.toolTip = "Clear the prompts and start a new object. Segments stay."
        self.resetButton.clicked.connect(self.onResetPrompts)
        live.addWidget(self.resetButton)
        self.autoCheck = qt.QCheckBox("Auto-run on click")
        self.autoCheck.setChecked(True)
        self.autoCheck.toolTip = "During a live session, predict after every prompt"
        live.addWidget(self.autoCheck)
        live.addStretch(1)
        body.addLayout(live)
        frame.setVisible(False)
        return frame

    def _buildOutput(self) -> qt.QFormLayout:
        form = _form()
        self.outputSelector = node_selector(
            "vtkMRMLSegmentationNode",
            none_text="New segmentation",
            tooltip="Where the main mask goes",
        )
        self.outputSelector.currentNodeChanged.connect(self._onOutputChanged)
        form.addRow(_form_label("Output"), self.outputSelector)
        self.replaceCheck = qt.QCheckBox("Replace existing segments")
        self.replaceCheck.toolTip = (
            "Remove this model's earlier segments from the output, instead of adding duplicates"
        )
        self.replaceCheck.toggled.connect(self._saveSettings)
        form.addRow(_form_label(""), self.replaceCheck)
        self.roiSelector = node_selector(
            "vtkMRMLMarkupsROINode",
            none_text="Whole volume",
            tooltip="Send only the voxels inside a Markups ROI, which needs less memory",
        )
        self.roiSelector.currentNodeChanged.connect(self._saveSettings)
        form.addRow(_form_label("Crop to ROI"), self.roiSelector)
        return form

    def _buildOptions(self) -> ctk.ctkCollapsibleButton:
        box = ctk.ctkCollapsibleButton()
        box.text = "Advanced options"
        outer = qt.QVBoxLayout(box)
        outer.setContentsMargins(0, 0, 0, 0)
        # The button hides its direct children. Rows that models show or hide sit one level down.
        content = qt.QWidget()
        outer.addWidget(content)
        column = qt.QVBoxLayout(content)
        self.advancedControls = ControlForm(self._saveControls)
        column.addWidget(self.advancedControls.widget)
        self.mirroringRow = qt.QWidget()
        mirroringLayout = qt.QHBoxLayout(self.mirroringRow)
        mirroringLayout.setContentsMargins(_LABEL_WIDTH + 10, 0, 0, 0)
        self.mirroringCheck = qt.QCheckBox("Use mirroring (slower)")
        self.mirroringCheck.toolTip = (
            "Average predictions on flipped copies of the scan. This can change the mask."
        )
        mirroringLayout.addWidget(self.mirroringCheck)
        self.mirroringRow.setVisible(False)
        column.addWidget(self.mirroringRow)
        form = _form()
        self.optionsEdit = qt.QLineEdit()
        self.optionsEdit.setPlaceholderText(_OPTIONS_PLACEHOLDER)
        self.optionsEdit.setClearButtonEnabled(True)
        self.optionsEdit.editingFinished.connect(self._syncMirroring)
        self.optionsEdit.toolTip = _OPTIONS_TOOLTIP
        form.addRow(_form_label("Options"), self.optionsEdit)
        column.addLayout(form)
        box.collapsed = True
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
        self._cancel.set()
        self.removeObservers()
        if self._tasks is not None:
            self._tasks.stop()
        self._endSession()
        self._markups.clear()
        self._discardRun()

    # ------------------------------------------------------------------ parameter node

    def _useParameterNode(self) -> None:
        """Show the settings saved in this scene. A new scene starts from the defaults."""
        node = self.logic.getParameterNode()
        self.logic.setDefaultParameters(node)
        self._node = node
        self._syncing = True
        try:
            for combo, name in (
                (self.categoryCombo, "Category"),
                (self.modalityCombo, "Modality"),
            ):
                combo.setCurrentIndex(max(combo.findData(node.GetParameter(name)), 0))
            self.showAllCheck.setChecked(node.GetParameter("ShowAll") == "true")
            self.replaceCheck.setChecked(node.GetParameter("ReplaceExisting") == "true")
            self.outputSelector.setCurrentNode(node.GetNodeReference("Output"))
            self.roiSelector.setCurrentNode(node.GetNodeReference("CropROI"))
            self.replaceCheck.setEnabled(self.outputSelector.currentNode() is not None)
        finally:
            self._syncing = False
        if self._models:
            self._fillModels(node.GetParameter("Model"))

    def _saveSettings(self, *_args: object) -> None:
        node = self._node
        if self._syncing or node is None:
            return
        with slicer.util.NodeModify(node):
            for name, value in (
                ("Model", self._selectedModelId()),
                ("Category", self._comboKey(self.categoryCombo)),
                ("Modality", self._comboKey(self.modalityCombo)),
                ("ShowAll", "true" if self.showAllCheck.isChecked() else "false"),
                ("ReplaceExisting", "true" if self.replaceCheck.isChecked() else "false"),
            ):
                if value or name != "Model":  # keep the saved model until the list loads
                    node.SetParameter(name, value)
            for role, selector in self._referenceWidgets().items():
                chosen = selector.currentNode()
                node.SetNodeReferenceID(role, chosen.GetID() if chosen else None)

    def _referenceWidgets(self) -> dict[str, slicer.qMRMLNodeComboBox]:
        return {
            "Output": self.outputSelector,
            "CropROI": self.roiSelector,
            **{f"Input.{key}": widget for key, widget in self._inputWidgets.items()},
            **{f"Mask.{key}": widget for key, widget in self._maskWidgets.items()},
        }

    def _savedControls(self) -> dict[str, object]:
        """The selected model's settings saved in the scene."""
        text = self._node.GetParameter(f"Controls.{self._selectedModelId()}") if self._node else ""
        return parse_extra_arguments(text)

    def _saveControls(self) -> None:
        model_id = self._selectedModelId()
        if self._node is not None and model_id:
            self._node.SetParameter(f"Controls.{model_id}", json.dumps(self._controlValues()))

    def _controlValues(self) -> dict[str, object]:
        return {**self.controls.values(), **self.advancedControls.values()}

    def _onOutputChanged(self, *_args: object) -> None:
        self.replaceCheck.setEnabled(self.outputSelector.currentNode() is not None)
        self._object = PromptedObject()  # its segments stay in the previous output
        self._saveSettings()

    def _output(self) -> tuple[slicer.vtkMRMLSegmentationNode | None, bool]:
        """The chosen output segmentation, and whether to replace segments in it."""
        target = cast("slicer.vtkMRMLSegmentationNode | None", self.outputSelector.currentNode())
        return target, target is not None and self.replaceCheck.isChecked()

    def _onSceneStartClose(self, _caller: object, _event: str) -> None:
        self._scene += 1
        if self._busy in _MODEL_WORK and self._busy != "download":
            self.onCancel()  # before the folders go, so the worker drops what it is opening
        self._endSession()
        self._markups.clear()

    def _onSceneChanged(self, _caller: object, _event: str) -> None:
        self._object = PromptedObject()
        self._showResults(ImportSummary())
        self.runStatus.setText("")
        self._useParameterNode()
        self._refreshPrompts()

    # ------------------------------------------------------------------ worker plumbing

    def _post(self, call: Callable[[], None]) -> None:
        """Queue ``call`` for the main thread; worker threads never touch Qt or MRML."""
        if self._tasks is not None:
            self._tasks.post(call)

    def _work(self, kind: str, task: Callable[[], None]) -> None:
        if self._tasks is None:
            return
        self._busy = kind
        self._cancel = threading.Event()
        self._tasks.run(
            task,
            lambda summary, detail, cancelled: self._failed(
                kind, summary, detail, cancelled=cancelled
            ),
            self._cancel,
        )

    def _tick(self) -> None:
        if self._busy in _MODEL_WORK and self._runStarted and not self._cancel.is_set():
            self._showRunText()
        if self._promptsDirty:
            self._promptsDirty = False
            self._refreshPrompts()
            if self._live() and self.autoCheck.isChecked():
                if self._busy:
                    self._promptsDirty = True  # predict when the current step ends
                elif any(self._markups.counts()):
                    self._predict()

    def _connect(self) -> tuple[list[ModelInfo], RuntimeInfo]:
        """List every model and read the server's version and paths. Runs on a worker."""
        client = McpHttpClient(self.server.endpoint)
        runtime = client.runtime_info()
        if runtime.version is None and self.server.executable is not None:
            version = executable_version(self.server.executable, self.home)
            runtime = replace(runtime, version=version)
        return client.list_models(None), runtime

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
            "live": ("ok", "Live"),
            "running": ("busy", "Running"),
            "error": ("error", "Error"),
        }
        if state == "ready" and self._live():
            state = "live"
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
        self.runCard.setEnabled(state in ("ready", "live", "running", "updating"))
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

    def _failed(self, kind: str, summary: str, detail: str, *, cancelled: bool = False) -> None:
        self._busy = ""
        self._runStarted = 0.0
        if kind in _MODEL_WORK:
            if kind != "predict":
                self._discardRun()
            if not self._live():
                self._endSession()
            self._setRunning(False)
            self.runStatus.setText(_tinted(_muted(), "Cancelled.") if cancelled else "")
            self._showState("ready" if self.server.alive() else "error")
            self._refreshPrompts()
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
            self._version = installed_version(self.home)
            self.server.executable = find_medmlx(self.home)
            self.modelCombo.clear()
            self._showState("error" if self._version else "absent")
        else:
            self._setRunning(False)
            self.runStatus.setText("")
            self._showState("ready" if self._models and self.server.alive() else "error")
        self.updateButton.setText("Check for updates")
        if not cancelled:
            self._showError(summary, detail)

    def _refreshInstallInfo(self) -> None:
        muted = _muted()
        lines: list[str] = []
        version = self._version or (self._runtime.version if self._runtime else None)
        if version:
            lines.append(f"<b>MedMLX {version}</b>")
        if self.server.executable is not None and self.server.executable != self.home.medmlx:
            lines.append(_tinted(muted, f"Using {_tilde_path(self.server.executable)}"))
        if self._models and not self.server.owned:
            running = self._runtime.version if self._runtime else None
            server = f"a MedMLX {running} server" if running else "a server"
            lines.append(
                _tinted(
                    muted, f"Using {server} started outside Slicer (127.0.0.1:{self.server.port})"
                )
            )
        if self._version:
            lines.append(_tinted(muted, _tilde_path(self.home.root)))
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
                self._post(self._absent)
                return
            self._post(lambda: self._starting(version))
            self.server.connect_or_start(executable, self._cancel)
            models, runtime = self._connect()
            self._post(lambda: self._ready(models, runtime))

        self._work("check", task)

    def _unsupported(self, problem: str) -> None:
        self._busy = ""
        self._showState("unsupported", problem)

    def _absent(self) -> None:
        self._busy = ""
        self._version = None
        self._models = []
        self._showState("absent")

    def _starting(self, version: str | None) -> None:
        self._version = version
        self._showState("starting")
        self.runStatus.setText(f'<span style="color:{_muted()}">Starting MedMLX…</span>')

    def _ready(self, models: list[ModelInfo], runtime: RuntimeInfo) -> None:
        self._busy = ""
        self._models = models
        self._runtime = runtime
        self._details.clear()
        self._readiness.clear()
        self.showAllCheck.setVisible(any(m.superseded_by or m.species != "human" for m in models))
        self._clearError()
        self._setRunning(False)
        self.runStatus.setText("")
        self._fillModels(self._node.GetParameter("Model") if self._node else "")
        self._showState("ready")
        if runtime.version and not is_compatible_version(runtime.version):
            self._showError(
                f"This server runs MedMLX {runtime.version}. This extension is made for "
                f"{PACKAGE_SPEC.partition(']')[2]}, so some models may not run.",
                "",
            )
        self._loadReadiness(None)

    def _loadReadiness(self, model_ids: list[str] | None) -> None:
        """Look up which weights are on disk, without holding up the panel."""
        endpoint = self.server.endpoint

        def work() -> None:
            try:
                found = McpHttpClient(endpoint).model_readiness(model_ids)
            except MedMLXError:
                return  # the badge stays hidden; running still works
            self._post(lambda: self._readinessDone(found))

        threading.Thread(target=work, daemon=True).start()

    def _readinessDone(self, found: dict[str, ModelReadinessInfo]) -> None:
        self._readiness.update(found)
        self._showWeights()

    def _showWeights(self) -> None:
        model_id = self._selectedModelId()
        info, details = self._readiness.get(model_id), self._details.get(model_id)
        if info is None or details is None:
            self.weightsRow.setVisible(False)
            return
        source = info.weights_source
        text = {
            "cache": _tinted(_GREEN, "\u2713 Cached"),
            "download": _tinted(_AMBER, "\u2193 Downloads on first run"),
            "manual": _tinted(_AMBER, "Needs local weights"),
        }.get(source, "")
        if not info.runtime_ready:
            text = _tinted(_RED, info.reason or "Not ready on this Mac")
        self.weightsLabel.setText(text)
        self.weightsLabel.toolTip = info.setup_hint or ""
        self.downloadButton.setVisible(
            info.runtime_ready and source == "download" and details.setup_supported
        )
        self.weightsRow.setVisible(bool(text))

    def onDownload(self) -> None:
        """Download the selected model's weights before the first run."""
        details = self._details.get(self._selectedModelId())
        if self._busy or details is None:
            return
        self._clearError()
        self._begin(time.monotonic())

        def task() -> None:
            client = McpHttpClient(self.server.endpoint)
            client.setup_model(details.id, self._cancel, self._status)
            found = client.model_readiness([details.id])
            self._post(lambda: self._downloaded(details, found))

        self._work("download", task)
        self._runProgress("Downloading weights", None)

    def _downloaded(self, details: ModelDetails, found: dict[str, ModelReadinessInfo]) -> None:
        self._end()
        self._readinessDone(found)
        self.runStatus.setText(f"{_tinted(_GREEN, _CHECK)}&nbsp; {details.label} is ready to run.")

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
            models, runtime = self._connect()
            self._post(lambda: self._ready(models, runtime))

        self._work("install", task)

    def _installed(self, version: str) -> None:
        self._version = version
        self._setInstallSteps(len(INSTALL_STEPS))
        self.installProgress.setValue(1000)
        self.installStatus.setText(f"MedMLX {version} installed.")
        self._showState("starting")

    # ------------------------------------------------------------------ models

    @staticmethod
    def _comboKey(combo: qt.QComboBox) -> str:
        # PythonQt exposes Qt properties, so currentData would be the value, not a method.
        data = combo.itemData(combo.currentIndex)
        return data if isinstance(data, str) else ""

    def _selectedModelId(self) -> str:
        return self._comboKey(self.modelCombo)

    def _fillModels(self, preferred: str = "") -> None:
        """List the models that match the filters, keeping the current choice if it does."""
        wanted = (
            preferred
            or self._selectedModelId()
            or self._settings.value(f"{_SETTINGS}/model", DEFAULT_MODEL)
        )
        shown = filter_models(
            self._models,
            query=self.searchEdit.text,
            category=self._comboKey(self.categoryCombo) or "all",
            modality=self._comboKey(self.modalityCombo) or "all",
            include_all=self.showAllCheck.isChecked(),
        )
        before = self._selectedModelId()
        self.modelCombo.blockSignals(True)
        self.modelCombo.clear()
        separated = False
        for model in shown:
            hidden = bool(model.superseded_by) or model.species != "human"
            if hidden and not separated and self.modelCombo.count:
                self.modelCombo.insertSeparator(self.modelCombo.count)
                separated = True
            self.modelCombo.addItem(model.label, model.id)
            self.modelCombo.setItemData(self.modelCombo.count - 1, model.summary, qt.Qt.ToolTipRole)
        self.modelCombo.setCurrentIndex(max(self.modelCombo.findData(wanted), 0))
        self.modelCombo.blockSignals(False)
        if not shown:
            self._clearModel("No models match. Clear the search or the filters.")
        elif self._selectedModelId() != before or preferred or not self._inputWidgets:
            self._onModelChanged()

    def _clearModel(self, message: str) -> None:
        """Empty the form when the filters leave nothing to choose."""
        self.modelInfo.setText(_tinted(_muted(), message))
        for widget in (self.weightsRow, self.optionRow, self.channelRow, self.mirroringRow):
            widget.setVisible(False)
        self._clearInputs()
        self.controls.build((), {})
        self.advancedControls.build((), {})
        self.promptCard.setVisible(False)
        self.runButton.setEnabled(False)

    def _onFilterChanged(self, *_args: object) -> None:
        if self._syncing:
            return
        self._fillModels()
        self._saveSettings()

    def _onOptionChanged(self, _index: int) -> None:
        self._buildInputs()

    def _onModelChanged(self, *_args: object) -> None:
        self._endSession()
        self._markups.clear()
        self._object = PromptedObject()
        self.mirroringRow.setVisible(False)
        self.mirroringCheck.setChecked(False)
        self.optionsEdit.setText("")
        self.weightsRow.setVisible(False)
        model_id = self._selectedModelId()
        if not model_id:
            return
        self._settings.setValue(f"{_SETTINGS}/model", model_id)
        if self._node is not None:
            self._node.SetParameter("Model", model_id)
        details = self._details.get(model_id)
        if details is not None:
            self._showModel(details)
            return
        self.runButton.setEnabled(False)
        self.modelInfo.setText(_tinted(_muted(), "Loading\u2026"))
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
            self.modelInfo.setText(_tinted(_RED, text))

    def _describeDone(self, details: ModelDetails) -> None:
        self._details[details.id] = details
        if details.id == self._selectedModelId():
            self._showModel(details)

    def _modelFacts(self, details: ModelDetails, guide: ModelGuide) -> list[str]:
        """Lines under the model menu: modality, structures, memory, notes and cautions."""
        muted = _muted()
        facts: list[str] = []
        modalities = sorted({s.modality for o in details.options for s in o.images if s.modality})
        if modalities:
            facts.append(" or ".join(modalities))
        elif guide.fact:
            facts.append(guide.fact)
        if details.label_count == 1:
            facts.append(details.single_label or "1 structure")
        elif details.label_count:
            facts.append(f"{details.label_count} structures")
        warning = ""
        if details.peak_memory_gb:
            ram_gib = memory_bytes() / (1 << 30)
            if ram_gib and details.peak_memory_gb > 0.75 * ram_gib:
                warning = (
                    f"Needs ~{details.peak_memory_gb:.0f} GB memory; this Mac has "
                    f"{ram_gib:.0f} GB. Crop to an ROI for a large scan."
                )
            elif details.peak_memory_gb >= 1:
                facts.append(f"~{details.peak_memory_gb:.0f} GB memory")
            else:
                facts.append("&lt;1 GB memory")
        lines = [_tinted(muted, " \u00b7 ".join(facts))] if facts else []
        if guide.note:
            lines.append(_tinted(muted, guide.note))
        listed = next((m for m in self._models if m.id == details.id), None)
        cautions: list[str] = []
        if listed is not None and listed.superseded_by:
            replacement = next(
                (m.label for m in self._models if m.id == listed.superseded_by),
                listed.superseded_by,
            )
            cautions.append(f"Replaced by {replacement}.")
        if listed is not None and listed.species != "human":
            cautions.append(f"Trained on {listed.species} scans.")
        if warning:
            cautions.append(warning)
        if cautions:
            lines.append(_tinted(_AMBER, " ".join(cautions)))
        return lines

    def _showModel(self, details: ModelDetails) -> None:
        guide = guide_for(details.id)
        self.mirroringRow.setVisible(details.supports_mirroring)
        self.modelInfo.setText("<br>".join(self._modelFacts(details, guide)))
        self.modelInfo.toolTip = details.summary.rstrip(".") + "." if details.summary else ""
        self.optionsEdit.setPlaceholderText(guide.placeholder)
        self.optionsEdit.toolTip = guide.tooltip
        self.optionCombo.blockSignals(True)
        self.optionCombo.clear()
        for option in details.options:
            self.optionCombo.addItem(option.title)
        self.optionCombo.blockSignals(False)
        self.optionRow.setVisible(len(details.options) > 1)
        saved = self._savedControls()
        common = [c for c in guide.controls if c.name not in _ADVANCED_CONTROLS]
        advanced = [c for c in guide.controls if c.name in _ADVANCED_CONTROLS]
        self.controls.build(common, saved)
        self.advancedControls.build(advanced, saved)
        self._buildInputs()
        kind = guide.interactive_kind
        self.promptCard.setVisible(bool(kind))
        self.boxButton.setVisible(kind != "vista3d")
        self.frameButton.setVisible(kind == "medsam2")
        # Sessions keep the model loaded, which needs a runtime with a cohort loader.
        self.liveButton.setVisible(details.cohort_supported)
        self.autoCheck.setVisible(details.cohort_supported)
        self._refreshPrompts()
        self._showWeights()

    def _currentOption(self) -> InputOption | None:
        details = self._details.get(self._selectedModelId())
        if details is None or not details.options:
            return None
        return details.options[max(self.optionCombo.currentIndex, 0)]

    def _clearInputs(self) -> None:
        while self.inputsForm.rowCount() > 0:
            self.inputsForm.removeRow(0)
        self._inputWidgets.clear()
        self._maskWidgets.clear()
        self._channelWidgets.clear()
        self._paramWidgets.clear()

    def _volumeTypes(self, details: ModelDetails) -> list[str]:
        color = ["vtkMRMLVectorVolumeNode"] if details.uses_pixels or details.supports_2d else []
        return ["vtkMRMLScalarVolumeNode", *color]

    def _buildInputs(self) -> None:
        """One selector per image and optional mask, plus required text arguments."""
        previous = {key: widget.currentNode() for key, widget in self._inputWidgets.items()}
        self._clearInputs()
        details = self._details.get(self._selectedModelId())
        option = self._currentOption()
        if details is None:
            return
        guide = guide_for(details.id)
        if option is None:
            self.inputsForm.addRow(_form_label(""), qt.QLabel("This model cannot run from Slicer."))
        for slot in option.images if option else ():
            selector = node_selector(
                *self._volumeTypes(details),
                none_text="Select a volume" if option and len(option.images) > 1 else "",
                tooltip=f"{slot.modality} volume" if slot.modality else "Volume",
            )
            saved = self._node.GetNodeReference(f"Input.{slot.key}") if self._node else None
            alone = option is not None and len(option.images) == 1
            selector.setCurrentNode(
                previous.get(slot.key) or saved or self._guessVolume(slot.title, alone)
            )
            selector.currentNodeChanged.connect(self._onInputChanged)
            self.inputsForm.addRow(_form_label(slot.title), selector)
            self._inputWidgets[slot.key] = selector
        for slot in details.optional_image_slots if option else ():
            selector = node_selector(
                "vtkMRMLSegmentationNode",
                none_text="None",
                tooltip="Optional segmentation. All of its segments are used.",
            )
            selector.setCurrentNode(None)
            self.inputsForm.addRow(_form_label(slot.title), selector)
            self._maskWidgets[slot.key] = selector
        in_controls = {control.name for control in guide.controls}
        for parameter in details.parameters:
            if parameter.name in in_controls:
                continue
            edit = qt.QLineEdit()
            edit.setPlaceholderText("Required")
            edit.toolTip = parameter.description
            self.inputsForm.addRow(_form_label(parameter.title), edit)
            self._paramWidgets[parameter.name] = edit
        self.channelRow.setVisible(guide.supports_multichannel_local and option is not None)
        self.removeChannelButton.setEnabled(False)
        self.runButton.setEnabled(option is not None)

    def _addChannel(self) -> None:
        selector = node_selector(
            "vtkMRMLScalarVolumeNode", none_text="Select a volume", tooltip="Next input channel"
        )
        selector.setCurrentNode(None)
        self._channelWidgets.append(selector)
        # Keep the channels together, above the required text arguments.
        row = len(self._inputWidgets) + len(self._channelWidgets) - 1
        self.inputsForm.insertRow(
            row, _form_label(f"Channel {len(self._channelWidgets) + 1}"), selector
        )
        self.removeChannelButton.setEnabled(True)

    def _removeChannel(self) -> None:
        if self._channelWidgets:
            row = len(self._inputWidgets) + len(self._channelWidgets) - 1
            self._channelWidgets.pop()
            self.inputsForm.removeRow(row)
        self.removeChannelButton.setEnabled(bool(self._channelWidgets))

    def _onInputChanged(self, *_args: object) -> None:
        self._object = PromptedObject()
        self._saveSettings()
        self._refreshPrompts()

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

    def _inputVolume(self) -> slicer.vtkMRMLScalarVolumeNode | None:
        """The first selected input volume, which prompts refer to."""
        for widget in self._inputWidgets.values():
            return cast("slicer.vtkMRMLScalarVolumeNode | None", widget.currentNode())
        return None

    # ------------------------------------------------------------------ prompts

    def _live(self) -> bool:
        return self._session is not None and self._session.is_open

    def _onPromptsChanged(self) -> None:
        self._promptsDirty = True  # handled in _tick, outside the Markups event

    def _place(self, kind: str) -> None:
        if self._inputVolume() is None:
            self._showError("Choose a volume first.", "")
            return
        self._clearError()
        self._markups.place(kind)

    def _placeInclude(self) -> None:
        self._place("positive")

    def _placeExclude(self) -> None:
        self._place("negative")

    def _placeBox(self) -> None:
        self._place("box")

    def _pinFrame(self) -> None:
        volume = self._inputVolume()
        if volume is not None:
            self._markups.pinned_frame = current_frame(volume)
            self._refreshPrompts()

    def _refreshPrompts(self) -> None:
        """Show the prompt counts and what the session allows."""
        details = self._details.get(self._selectedModelId())
        if details is None or not guide_for(details.id).interactive_kind:
            return
        positive, negative, box = self._markups.counts()
        parts: list[str] = []
        if positive:
            parts.append(_tinted(_GREEN, f"{positive} include"))
        if negative:
            parts.append(_tinted(_RED, f"{negative} exclude"))
        if box:
            parts.append(_tinted(_AMBER, "1 box"))
        if self._markups.pinned_frame is not None:
            parts.append(f"slice {self._markups.pinned_frame + 1}")
        prompts = " \u00b7 ".join(parts) or _tinted(_muted(), "none yet")
        self.promptStatus.setText(f"<b>Interactive prompts</b>&nbsp; {prompts}")
        live = self._live()
        self.liveButton.setText("End live session" if live else "Start live session")
        self.runButton.setText("Predict" if live else "Run")
        self._enableControls()

    def onToggleSession(self) -> None:
        """Load the model once and keep it ready for prompts, or unload it."""
        if self._busy:
            return
        if self._session is not None:
            self._endSession()
            self._showState("ready")
            self.runStatus.setText("")
            self._refreshPrompts()
            return
        request = self._request(live=True)
        prepared = self._prepare(request) if request else None
        if request is None or prepared is None:
            return
        session = self.logic.liveSession(self.server.endpoint, prepared)
        self._session = session
        self._livePrepared = prepared
        self._liveVolume = prepared.reference
        self._openSession(session)

    def _openSession(self, session: InteractiveSession) -> None:
        self._begin(time.monotonic())
        scene = self._scene

        def task() -> None:
            self._startServer()
            session.open(self._cancel, self._status)  # closes the model again if cancelled
            self._post(lambda: self._sessionOpened(scene))

        self._work("session", task)

    def _sessionOpened(self, scene: int) -> None:
        if self._cancel.is_set() or scene != self._scene:
            self._endSession()
            self._failed("session", "Cancelled.", "", cancelled=True)
            return
        self._end()
        self._loadReadiness([self._selectedModelId()])
        self._refreshPrompts()
        masked = (
            self._livePrepared is not None and "prompt_mask_path" in self._livePrepared.arguments
        )
        self.runStatus.setText(
            "The model is loaded. Click Predict to start from the mask."
            if masked
            else "The model is loaded. Add a point or a box."
        )
        if any(self._markups.counts()):
            self._promptsDirty = True

    def _predict(self) -> None:
        """Send the current prompts to the live session and update the object's segment."""
        session, prepared, volume = self._session, self._livePrepared, self._liveVolume
        if self._busy or session is None or prepared is None or volume is None:
            return
        kind = guide_for(prepared.details.id).interactive_kind
        try:
            prompts = self._markups.collect(volume, kind)
            if prepared.crop is not None:
                prompts = prompts.within(prepared.crop)
        except MedMLXError as error:
            self._showError(str(error), "")
            return
        # The output can change during a session. It is locked while a prediction runs.
        target, replacing = self._output()
        prepared = replace(prepared, target=target, replace_existing=replacing)
        self._clearError()
        started = time.monotonic()
        self._begin(started)

        def task() -> None:
            result = session.predict(prompts, self._cancel, self._status)
            self._post(lambda: self._predicted(prepared, result, started))

        self._work("predict", task)

    def _predicted(self, prepared: PreparedRun, result: JobResult, started: float) -> None:
        if self._cancel.is_set():
            self._failed("predict", "Cancelled.", "", cancelled=True)
            return
        self._finish(prepared, result, started, live=True)
        self._refreshPrompts()

    def onResetPrompts(self) -> None:
        """Clear the prompts and begin another object. Finished segments stay."""
        if self._busy:
            return
        self._markups.clear()
        self._promptsDirty = False
        self._object = PromptedObject(
            self._object.number + bool(self._object.segment_ids), self._object.node
        )
        if self._session is not None:
            self._session.reset()
        self._refreshPrompts()

    def _endSession(self) -> None:
        """Unload the live model without blocking Slicer."""
        session, self._session = self._session, None
        prepared, self._livePrepared = self._livePrepared, None
        self._liveVolume = None
        if session is not None:
            # Closing waits for a prediction in progress. Cancelling stops it.
            stop = session.cancel if self._busy == "predict" else session.close
            threading.Thread(target=stop, daemon=True).start()
        if prepared is not None:
            shutil.rmtree(prepared.folder, ignore_errors=True)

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

    def _request(self, *, live: bool = False) -> RunRequest | None:
        """Read the panel into a :class:`RunRequest`, or show what is missing."""
        details = self._details.get(self._selectedModelId())
        option = self._currentOption()
        if details is None or option is None:
            return None
        self._syncMirroring()
        parameters: dict[str, object] = {}
        for name, edit in self._paramWidgets.items():
            if not edit.text.strip():
                self._showError(f"Enter a value for {name.replace('_', ' ')}.", "")
                return None
            value = parse_text_value(edit.text)
            if name == "weights_path":
                value = str(Path(str(value)).expanduser())
            parameters[name] = value
        channels = [widget.currentNode() for widget in self._channelWidgets]
        if None in channels:
            self._showError("Choose a volume for every channel, or remove the channel.", "")
            return None
        target, replacing = self._output()
        request = RunRequest(
            details=details,
            option=option,
            volumes={
                key: cast("slicer.vtkMRMLScalarVolumeNode", node)
                for key, widget in self._inputWidgets.items()
                if (node := widget.currentNode()) is not None
            },
            controls=self._controlValues(),
            parameters=parameters,
            options_text=self.optionsEdit.text,
            mirroring=self.mirroringCheck.isChecked(),
            masks={
                key: cast("slicer.vtkMRMLSegmentationNode", node)
                for key, widget in self._maskWidgets.items()
                if (node := widget.currentNode()) is not None
            },
            channels=[cast("slicer.vtkMRMLScalarVolumeNode", node) for node in channels],
            roi=cast("slicer.vtkMRMLMarkupsROINode | None", self.roiSelector.currentNode()),
            target=target,
            replace_existing=replacing,
            live=live,
        )
        kind = guide_for(details.id).interactive_kind
        volume = self._inputVolume()
        # A live session starts from the prompt mask, which needs its slice.
        masked = "prompt_mask_path" in request.masks
        if kind and volume is not None and (masked or not live):
            try:
                request.prompts = self._markups.collect(volume, kind)
            except MedMLXError as error:
                self._showError(str(error), "")
                return None
        return request

    def _prepare(self, request: RunRequest) -> PreparedRun | None:
        """Export the inputs, or show why that failed. Nothing is running yet."""
        self._clearError()
        runtime = self._runtime
        try:
            return self.logic.prepareRun(
                request,
                server_root=Path(runtime.root) if runtime else None,
                restrict_paths=runtime is not None and runtime.restrict_paths,
            )
        except MedMLXError as error:
            self._showError(str(error), "")
        except Exception:  # shown to the user with the traceback
            self._showError("The input could not be prepared.", traceback.format_exc())
        return None

    def _startServer(self) -> None:
        """Start the server again if it stopped since the last run. Runs on a worker."""
        self.server.connect_or_start(self.server.executable or find_medmlx(self.home), self._cancel)

    def onRun(self) -> None:
        """Export the volumes, run the model on the server and import its results."""
        if self._busy:
            return
        if self._session is not None:
            self._predict()
            return
        request = self._request()
        if request is None:
            return
        warnings = self.logic.inputWarnings(request)
        if warnings and not slicer.util.confirmOkCancelDisplay(
            "\n\n".join(warnings) + "\n\nRun anyway?", windowTitle="MedMLX"
        ):
            return
        # Include Slicer's volume export and mask import in the elapsed time.
        started = time.monotonic()
        prepared = self._prepare(request)
        if prepared is None:
            return
        self._markups.stop_placing()
        self._prepared = prepared
        self._begin(started)
        prompted = request.prompts is not None and not request.prompts.empty

        def task() -> None:
            self._startServer()
            result = self.logic.executeModel(
                self.server.endpoint, prepared, self._cancel, self._status
            )
            self._post(lambda: self._ran(prepared, result, started, prompted))

        self._work("run", task)

    def _status(self, text: str, fraction: float | None) -> None:
        self._post(lambda: self._runProgress(text, fraction))

    def _begin(self, started: float) -> None:
        self._runStarted = started
        self._setRunning(True)
        self._showState("running")

    def _end(self) -> None:
        self._busy = ""
        self._runStarted = 0.0
        self._setRunning(False)
        self.runStatus.setText("")
        self._showState("ready")

    def _enableControls(self) -> None:
        """Lock the inputs during work, and the image and settings during a live session."""
        running, held = bool(self._runStarted), self._session is not None
        for control in (
            self.categoryCombo,
            self.modalityCombo,
            self.searchEdit,
            self.modelCombo,
            self.showAllCheck,
            self.optionCombo,
            *self._inputWidgets.values(),
            *self._maskWidgets.values(),
            *self._channelWidgets,
            *self._paramWidgets.values(),
            self.addChannelButton,
            self.controls.widget,
            self.advancedControls.widget,
            self.roiSelector,
            self.optionsEdit,
            self.mirroringCheck,
            self.downloadButton,
        ):
            control.setEnabled(not running and not held)
        self.removeChannelButton.setEnabled(bool(self._channelWidgets) and not running and not held)
        self.outputSelector.setEnabled(not running)
        self.replaceCheck.setEnabled(not running and self.outputSelector.currentNode() is not None)
        self.liveButton.setEnabled(not running)
        self.resetButton.setEnabled(not running)

    def _setRunning(self, running: bool) -> None:
        self.runButton.setVisible(not running)
        self.runCancel.setVisible(running)
        self.runCancel.setEnabled(running)
        self.runProgress.setVisible(running)
        self.runProgress.setRange(0, 0)
        self._enableControls()
        if running:
            self._runText = ""
            if self._session is None:
                self._showResults(ImportSummary())

    def _runProgress(self, text: str, fraction: float | None) -> None:
        if self._busy not in _MODEL_WORK or self._cancel.is_set():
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
        """Cancel the install, download, session or run in progress."""
        self._cancel.set()
        self.runCancel.setEnabled(False)
        self.installCancel.setEnabled(False)
        self.runStatus.setText(_tinted(_muted(), "Cancelling\u2026"))
        self.installStatus.setText("Cancelling\u2026")
        session = self._session
        if session is not None and self._busy == "predict":
            # A session step has no cancel of its own. Stopping the worker ends it.
            threading.Thread(target=session.cancel, daemon=True).start()

    def _discardRun(self) -> None:
        prepared, self._prepared = self._prepared, None
        if prepared is not None:
            shutil.rmtree(prepared.folder, ignore_errors=True)

    def _ran(
        self, prepared: PreparedRun, result: JobResult, started: float, prompted: bool
    ) -> None:
        if self._cancel.is_set():
            self._failed("run", "Cancelled.", "", cancelled=True)
            return
        try:
            self._finish(prepared, result, started, live=prompted)
        finally:
            self._discardRun()
        self._loadReadiness([prepared.details.id])

    def _finish(
        self, prepared: PreparedRun, result: JobResult, started: float, *, live: bool
    ) -> None:
        """Import the results and describe them. ``live`` updates the prompted object."""
        self._end()
        try:
            if live:
                summary = self.logic.importPrediction(prepared, result, self._object)
            else:
                summary = self.logic.importArtifacts(prepared, result)
        except MedMLXError as error:
            self._showError(str(error).splitlines()[0], str(error))
            return
        except Exception:  # shown to the user; the panel must not stay in "running"
            self._showError("The results could not be imported.", traceback.format_exc())
            return
        elapsed = _format_seconds(time.monotonic() - started)
        note = ""
        if self.mirroringCheck.isChecked() and result.mirroring_used is False:
            note = "<br>These weights do not use mirroring."
        described = summary.describe()
        if described:
            self.runStatus.setText(
                f"{_tinted(_GREEN, _CHECK)}&nbsp; {described} in {elapsed}{note}"
            )
        else:
            empty = "No detections" if summary.detections == 0 else "No structures found"
            self.runStatus.setText(f"{empty} ({elapsed}).{note}")
        self._showResults(summary)
        foreground = summary.volumes[0] if prepared.details.task == "correspondence" else None
        slicer.util.setSliceViewerLayers(
            background=prepared.reference,
            foreground=foreground if summary.volumes else None,
            foregroundOpacity=0.5 if foreground else None,
            fit=False,
        )

    def _showResults(self, summary: ImportSummary) -> None:
        """Offer the 3D view, the table and the report when the run produced them."""
        self._lastSegmentation = summary.segmentation
        if summary.segmentation is None and summary.secondary_segmentations:
            self._lastSegmentation = summary.secondary_segmentations[0]
        self._lastTable = summary.tables[0] if summary.tables else None
        self._report = summary.report_text
        self.show3DButton.setVisible(self._lastSegmentation is not None)
        self.tableButton.setVisible(self._lastTable is not None)
        self.reportButton.setVisible(bool(self._report))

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

    def onShowTable(self) -> None:
        """Open the run's first table in the layout's table view."""
        table = self._lastTable
        layout = slicer.app.layoutManager()
        if table is None or layout is None or not slicer.mrmlScene.IsNodePresent(table):
            self.tableButton.setVisible(False)
            return
        layout.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpTableView)
        logic = slicer.app.applicationLogic()
        logic.GetSelectionNode().SetActiveTableID(table.GetID())
        logic.PropagateTableSelection()

    def onShowReport(self) -> None:
        """Show the run's text report."""
        dialog = qt.QDialog(slicer.util.mainWindow())
        dialog.setWindowTitle("MedMLX report")
        dialog.resize(640, 480)
        column = qt.QVBoxLayout(dialog)
        text = qt.QPlainTextEdit()
        text.setReadOnly(True)
        text.setPlainText(self._report)
        text.setFont(qt.QFontDatabase.systemFont(qt.QFontDatabase.FixedFont))
        column.addWidget(text)
        dialog.exec()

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
            installer.cancel = self._cancel
            self.server.stop()
            version = installer.upgrade(progress)
            self._post(lambda: self._updated(version))
            self.server.connect_or_start(self.home.medmlx, self._cancel)
            models, runtime = self._connect()
            self._post(lambda: self._ready(models, runtime))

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
    """Export, import and prompt tests on synthetic data; they need no MedMLX server."""

    def setUp(self) -> None:
        slicer.mrmlScene.Clear(0)

    def runTest(self) -> None:
        """Reload and Test calls this alone; unittest calls ``setUp`` and the test itself."""
        for test in (
            self.test_MedMLX1,
            self.test_MedMLXAnatomy,
            self.test_MedMLXCrop,
            self.test_MedMLXTable,
            self.test_MedMLXImages,
            self.test_MedMLXPrompts,
            self.test_MedMLXReplace,
            self.test_MedMLXArchive,
            self.test_MedMLXArguments,
            self.test_MedMLXSession,
            self.test_MedMLXPanel,
        ):
            self.setUp()
            test()

    def test_MedMLX1(self) -> None:
        """Round-trip a rotated, anisotropic volume under a parent transform."""
        import SimpleITK as sitk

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

    def _obliqueVolume(self, array: NDArray[np.generic]) -> slicer.vtkMRMLScalarVolumeNode:
        volume = slicer.util.addVolumeFromArray(array)
        volume.SetSpacing(1.5, 0.8, 2.5)
        volume.SetOrigin(-10.0, 25.0, 7.0)
        volume.SetIJKToRASDirections(0, -1, 0, 1, 0, 0, 0, 0, 1)
        return volume

    def test_MedMLXAnatomy(self) -> None:
        """Segments get anatomical colors and terminology, and replace only their namesakes."""
        array = np.zeros((6, 8, 10), dtype=np.uint8)
        array[1:3, 2:5, 3:9] = 1
        array[4, 1:3, 1:4] = 2
        volume = self._obliqueVolume(array)
        names = {1: "liver", 2: "kidney_left"}
        labels = {
            value: LabelInfo(
                value, name, anatomical_color(name, value), terminology_for_label(name)
            )
            for value, name in names.items()
        }
        logic = MedMLXLogic()
        with tempfile.TemporaryDirectory(prefix="medmlx-test-") as scratch:
            path = logic.exportVolume(volume, Path(scratch) / "mask.nii")
            target = logic.importMask(path, labels, volume, None, "MedMLXAnatomy")
            segments = target.GetSegmentation()
            for segment_id, name in segment_names(target).items():
                segment = segments.GetSegment(segment_id)
                value = next(value for value, known in names.items() if known == name)
                for actual, expected in zip(segment.GetColor(), labels[value].color):
                    self.assertTrue(abs(actual - expected) <= 1 / 255)  # stored as bytes
                tag = vtk.mutable("")
                self.assertTrue(segment.GetTag(segment.GetTerminologyEntryTagName(), tag))
                info = labels[value].terminology
                self.assertTrue(info is not None and info.type_code in str(tag))

            manual = segments.AddEmptySegment("", "manual")
            logic.importMask(path, labels, volume, target, "MedMLXAnatomy")
            self.assertEqual(segments.GetNumberOfSegments(), 5)
            logic.importMask(path, labels, volume, target, "MedMLXAnatomy", replace_existing=True)
            self.assertEqual(
                sorted(segment_names(target).values()), ["kidney_left", "liver", "manual"]
            )
            self.assertEqual(segment_names(target).get(manual), "manual")

            # Voxels that a model did not look at are not a structure.
            labels[2] = LabelInfo(2, "uncovered", color_for_label(2))
            seen = logic.importMask(path, labels, volume, None, "MedMLXCovered")
            self.assertEqual(list(segment_names(seen).values()), ["liver"])

    def test_MedMLXCrop(self) -> None:
        """A mask predicted on a crop lands on the same voxels of the whole scan."""
        array = np.zeros((6, 8, 10), dtype=np.uint8)
        array[2:4, 2:5, 3:7] = 1
        volume = self._obliqueVolume(array)
        matrix = vtk.vtkMatrix4x4()
        volume.GetIJKToRASMatrix(matrix)
        # The corners of voxels I 2 to 7, J 1 to 5 and K 1 to 4.
        corners = [
            matrix.MultiplyPoint((i, j, k, 1.0)) for i, j, k in ((1.5, 0.5, 0.5), (7.5, 5.5, 4.5))
        ]
        roi = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsROINode")
        roi.SetCenter(*((corners[0][n] + corners[1][n]) / 2 for n in range(3)))
        roi.SetSize(*(abs(corners[0][n] - corners[1][n]) for n in range(3)))
        logic = MedMLXLogic()
        with tempfile.TemporaryDirectory(prefix="medmlx-test-") as scratch:
            path = logic.exportVolume(volume, Path(scratch) / "crop.nii", roi_node=roi)
            cropped = slicer.util.loadLabelVolume(str(path), {"show": False})
            self.assertEqual(cropped.GetImageData().GetDimensions(), (6, 5, 4))
            labels = {1: LabelInfo(1, "structure", color_for_label(1))}
            target = logic.importMask(path, labels, volume, None, "MedMLXCrop")
            segment_id = target.GetSegmentation().GetNthSegmentID(0)
            mask = slicer.util.arrayFromSegmentBinaryLabelmap(target, segment_id, volume)
            self.assertTrue(bool(((mask != 0) == (array == 1)).all()))

    def test_MedMLXTable(self) -> None:
        """A CSV result becomes a table that keeps its text."""
        with tempfile.TemporaryDirectory(prefix="medmlx-test-") as scratch:
            path = Path(scratch) / "volumes.csv"
            path.write_text('structure,volume_ml\nliver,1234.50\n"kidney, left",134\n', "utf-8")
            node = import_table(path, "MedMLXTable")
        self.assertTrue(node.IsA("vtkMRMLTableNode"))
        table = node.GetTable()
        self.assertEqual((table.GetNumberOfRows(), table.GetNumberOfColumns()), (2, 2))
        self.assertEqual(table.GetColumnName(1), "volume_ml")
        self.assertEqual(table.GetValue(0, 1).ToString(), "1234.50")
        self.assertEqual(table.GetValue(1, 0).ToString(), "kidney, left")

    def test_MedMLXImages(self) -> None:
        """A color image exports as PNG, and as the JPEG folder that MedSAM2 reads."""
        import SimpleITK as sitk

        pixels = np.zeros((1, 16, 24, 3), dtype=np.uint8)
        pixels[:, :8, :, 0] = 255
        pixels[:, 8:, :, 2] = 255
        volume = slicer.util.addVolumeFromArray(pixels, nodeClassName="vtkMRMLVectorVolumeNode")
        logic = MedMLXLogic()
        with tempfile.TemporaryDirectory(prefix="medmlx-test-") as scratch:
            png = logic.exportVolume(volume, Path(scratch) / "image.png")
            written = sitk.GetArrayFromImage(sitk.ReadImage(str(png)))
            self.assertTrue(bool((written == pixels[0]).all()))
            folder = logic.exportVolume(
                volume, Path(scratch) / "frames", export_2d_format="jpeg_dir"
            )
            self.assertEqual([item.name for item in folder.iterdir()], ["00000.jpg"])
            frame = sitk.GetArrayFromImage(sitk.ReadImage(str(folder / "00000.jpg")))
            self.assertEqual(frame.shape, (16, 24, 3))
            # JPEG is lossy. Check that the red half is still the upper one.
            self.assertTrue(frame[2, 12, 0] > 200 and frame[13, 12, 2] > 200)

    def test_MedMLXPrompts(self) -> None:
        """Clicks in world space become voxel indices, also under a parent transform."""
        volume = self._obliqueVolume(np.zeros((6, 8, 10), dtype=np.int16))
        transform = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLinearTransformNode")
        shift = vtk.vtkMatrix4x4()
        shift.SetElement(0, 3, 37.0)
        transform.SetMatrixTransformToParent(shift)
        volume.SetAndObserveTransformNodeID(transform.GetID())
        matrix = vtk.vtkMatrix4x4()
        volume.GetIJKToRASMatrix(matrix)
        markups = PromptMarkups()
        for kind, voxel in (("positive", (3.0, 4.0, 2.0)), ("negative", (6.0, 1.0, 2.0))):
            markups.place(kind)
            self._checkPlacing("vtkMRMLMarkupsFiducialNode", markups.node(kind), persistent=True)
            node = markups.node(kind)
            assert node is not None
            x, y, z, _ = matrix.MultiplyPoint((*voxel, 1.0))
            node.AddControlPointWorld(x + 37.0, y, z)
        prompts = markups.collect(volume, "medsam2")
        self.assertEqual(prompts.points, ((3, 4, 2, 1), (6, 1, 2, 0)))
        self.assertEqual(prompts.frame_index, 2)
        markups.place("box")
        self._checkPlacing("vtkMRMLMarkupsROINode", markups.node("box"), persistent=False)
        markups.clear()
        self.assertEqual(slicer.util.getNodesByClass("vtkMRMLMarkupsFiducialNode"), [])

        # A node that the user deletes can live on in the undo history. It must stay silent.
        changes: list[str] = []
        markups = PromptMarkups(lambda: changes.append("changed"))
        markups.place("positive")
        deleted = markups.node("positive")
        assert deleted is not None
        slicer.mrmlScene.RemoveNode(deleted)
        self.assertEqual(markups.node("positive"), None)
        changes.clear()
        deleted.AddControlPoint(0.0, 0.0, 0.0)
        self.assertEqual(changes, [])
        markups.clear()

    def _checkPlacing(
        self, class_name: str, node: slicer.vtkMRMLMarkupsNode | None, *, persistent: bool
    ) -> None:
        """Slicer picks the placement tool from the class name, not from the active node."""
        logic = slicer.app.applicationLogic()
        selection, interaction = logic.GetSelectionNode(), logic.GetInteractionNode()
        assert node is not None
        self.assertEqual(selection.GetActivePlaceNodeClassName(), class_name)
        self.assertEqual(selection.GetActivePlaceNodeID(), node.GetID())
        self.assertEqual(interaction.GetCurrentInteractionMode(), interaction.Place)
        self.assertEqual(bool(interaction.GetPlaceModePersistence()), persistent)

    def _segmentArrays(
        self, node: slicer.vtkMRMLSegmentationNode, volume: slicer.vtkMRMLScalarVolumeNode
    ) -> dict[str, NDArray[np.bool_]]:
        return {
            name: slicer.util.arrayFromSegmentBinaryLabelmap(node, segment_id, volume) != 0
            for segment_id, name in segment_names(node).items()
        }

    def test_MedMLXReplace(self) -> None:
        """Replace removes only what the new mask holds, and only this model's own nodes."""
        both = np.zeros((6, 8, 10), dtype=np.uint8)
        both[1:3, 2:5, 3:9] = 1
        both[4, 1:3, 1:4] = 2
        volume = self._obliqueVolume(both)
        labels = {n: LabelInfo(n, name, color_for_label(n)) for n, name in ((1, "a"), (2, "b"))}
        logic = MedMLXLogic()
        with tempfile.TemporaryDirectory(prefix="medmlx-test-") as scratch:
            root = Path(scratch)
            full = logic.exportVolume(volume, root / "full.nii")
            only = self._obliqueVolume(both * (both == 1))
            partial = logic.exportVolume(only, root / "partial.nii")
            target = logic.importMask(full, labels, volume, None, "MedMLXReplace")
            kept = {name: key for key, name in segment_names(target).items()}
            logic.importMask(partial, labels, volume, target, "", replace_existing=True)
            names = segment_names(target)
            self.assertEqual(sorted(names.values()), ["a", "b"])
            self.assertTrue(kept["b"] in names and kept["a"] not in names)

            # SAM 3 objects replace SAM 3 objects, whatever else has a similar name.
            image = slicer.util.addVolumeFromArray(np.zeros((1, 8, 10), dtype=np.uint8))
            stack = np.zeros((2, 8, 10), dtype=bool)
            stack[0, 1:4, 1:5] = stack[1, 2:6, 3:8] = True
            _write_array(root / "masks.npy", stack)
            drawn = logic.importMask(
                root / "masks.npy", {}, image, None, "MedMLXObjects", is_npy_instances=True
            )
            manual = drawn.GetSegmentation().AddEmptySegment("", "object_by_hand")
            for _ in range(2):
                logic.importMask(
                    root / "masks.npy",
                    {},
                    image,
                    drawn,
                    "",
                    replace_existing=True,
                    is_npy_instances=True,
                )
            names = segment_names(drawn)
            self.assertEqual(sorted(names.values()), ["object_1", "object_2", "object_by_hand"])
            self.assertTrue(manual in names)

            # An extra mask reuses the node of the same model, scan and role. Names do not count.
            extra = MaskArtifact("lobes", str(full), "Lobes", labels)
            artifacts = RunArtifacts((extra,), (), (), ())

            def run(model_id: str) -> slicer.vtkMRMLSegmentationNode:
                summary = import_all_artifacts(
                    artifacts, volume, None, "Scan", replace_existing=True, model_id=model_id
                )
                return summary.secondary_segmentations[0]

            mine = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", "Scan Lobes")
            mine.GetSegmentation().AddEmptySegment("", "a")
            first = run("siam-v4")
            self.assertTrue(first.GetID() != mine.GetID())
            first.SetName("Renamed")
            self.assertEqual(run("siam-v4").GetID(), first.GetID())
            self.assertEqual(first.GetSegmentation().GetNumberOfSegments(), 2)
            self.assertTrue(run("synthseg").GetID() != first.GetID())
            self.assertEqual(list(segment_names(mine).values()), ["a"])

    def test_MedMLXArchive(self) -> None:
        """BioMedParse's 2D masks land on the pixels of a color image, overlaps included."""
        pixels = np.zeros((1, 16, 24, 3), dtype=np.uint8)
        pixels[0, :8, :, 0] = 255
        volume = slicer.util.addVolumeFromArray(pixels, nodeClassName="vtkMRMLVectorVolumeNode")
        volume.SetSpacing(0.5, 0.75, 2.0)
        volume.SetOrigin(-3.5, 5.0, 8.0)
        masks = np.zeros((3, 16, 24), dtype=bool)  # neither mask is symmetric
        masks[0, 1:9, 2:13] = True
        masks[1, 6:15, 9:20] = True
        texts = ["liver", "left kidney", "spleen"]  # the spleen is not in the image
        labels = {
            value: LabelInfo(
                value, text, anatomical_color(text, value), terminology_for_label(text)
            )
            for value, text in enumerate(texts, start=1)
        }
        expected = {"liver": masks[:1], "left kidney": masks[1:2]}
        merged = np.zeros((16, 24), dtype=np.uint16)
        merged[masks[0]] = 1
        merged[masks[1]] = 2
        logic = MedMLXLogic()
        with tempfile.TemporaryDirectory(prefix="medmlx-test-") as scratch:
            path = Path(scratch) / "segmentation.npz"
            _write_archive(path, masks=masks, prompts=np.array(texts))
            # A server can omit the labels. The archive names its own masks.
            for known in (labels, {}):
                node = logic.importMask(path, known, volume, None, "Archive", is_npz_masks=True)
                found = self._segmentArrays(node, volume)
                self.assertEqual(set(found), set(expected))
                for name, mask in expected.items():
                    self.assertTrue(bool((found[name] == mask).all()), name)
                for segment_id, name in segment_names(node).items():
                    segment = node.GetSegmentation().GetSegment(segment_id)
                    info = next(info for info in labels.values() if info.name == name)
                    for actual, wanted in zip(segment.GetColor(), info.color):
                        self.assertTrue(abs(actual - wanted) <= 1 / 255)
                    tag = vtk.mutable("")
                    self.assertTrue(segment.GetTag(segment.GetTerminologyEntryTagName(), tag))
                    assert info.terminology is not None
                    self.assertTrue(info.terminology.type_code in str(tag))

            # A label image agrees with the same labels written as PNG.
            flat = slicer.util.addVolumeFromArray(merged[np.newaxis])
            png = logic.exportVolume(flat, Path(scratch) / "mask.png")
            reference = self._segmentArrays(
                logic.importMask(png, labels, volume, None, "Image"), volume
            )
            self.assertTrue(bool((reference["liver"] == (merged == 1)).all()))
            for shaped in (merged, merged[np.newaxis]):
                _write_archive(path, segs=shaped)
                node = logic.importMask(path, labels, volume, None, "Labels", is_npz_masks=True)
                found = self._segmentArrays(node, volume)
                self.assertEqual(set(found), set(reference))
                for name, mask in reference.items():
                    self.assertTrue(bool((found[name] == mask).all()), name)

    def _details(self, model_id: str) -> ModelDetails:
        return parse_model_details({"id": model_id, "parameters": [{"name": "image_path"}]})

    def test_MedMLXArguments(self) -> None:
        """Existing masks reach the runner with the arguments that go with them."""
        volume = self._obliqueVolume(np.zeros((6, 8, 10), dtype=np.int16))
        segmentation = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode")
        segmentation.CreateDefaultDisplayNodes()
        segmentation.SetReferenceImageGeometryParameterFromVolumeNode(volume)
        mask = np.zeros((6, 8, 10), dtype=np.uint8)
        mask[3:5, 2:5, 3:7] = 1
        segment_id = segmentation.GetSegmentation().AddEmptySegment("", "lesion")
        slicer.util.updateSegmentBinaryLabelmapFromArray(mask, segmentation, segment_id, volume)
        logic = MedMLXLogic()

        def prepare(model_id: str, key: str, **values: object) -> PreparedRun:
            details = self._details(model_id)
            request = RunRequest(
                details, details.options[0], {"image_path": volume}, masks={key: segmentation}
            )
            prepared = logic.prepareRun(replace(request, **values))
            self._folders.append(prepared.folder)
            return prepared

        self._folders: list[Path] = []
        try:
            measured = prepare("measure", "mask_path", controls={"preset": "", "mode": "fast"})
            self.assertEqual(measured.arguments["labels"], {"1": "lesion"})
            self.assertTrue(Path(str(measured.arguments["mask_path"])).is_file())
            self.assertTrue(not {"mode", "preset"} & measured.arguments.keys())

            # MedSAM2 accepts voxels on the prompted slice only, and no points beside them.
            for live in (False, True):
                prompts = Prompts((10, 8, 6), frame_index=4)
                seeded = prepare("medsam2", "prompt_mask_path", prompts=prompts, live=live)
                self.assertEqual(seeded.arguments["frame_index"], 4)
                written = slicer.util.loadVolume(
                    str(seeded.arguments["prompt_mask_path"]), {"show": False}
                )
                expected = np.zeros((6, 8, 10), dtype=np.uint8)
                expected[4, 2:5, 3:7] = 1
                self.assertTrue(bool((slicer.util.arrayFromVolume(written) == expected).all()))
            try:
                prepare("medsam2", "prompt_mask_path", prompts=Prompts((10, 8, 6), frame_index=0))
                raise AssertionError("A slice without the mask was accepted")
            except MedMLXError as error:
                self.assertTrue("4 to 5" in str(error))
        finally:
            for folder in self._folders:
                shutil.rmtree(folder, ignore_errors=True)

    def test_MedMLXSession(self) -> None:
        """A session that fails or is cancelled while it opens leaves no model loaded."""

        def point(*voxel: int) -> Prompts:
            return Prompts((10, 8, 6), ((voxel[0], voxel[1], voxel[2], 1),))

        def status(_text: str, _fraction: float | None) -> None:
            pass

        client, cancel = _FakeClient(), threading.Event()
        session = InteractiveSession(client, "nninteractive", "nninteractive", {}, "out")
        client.failing = "set_image"
        for stop in (False, True):  # a failure, then a cancel during set_image
            if stop:
                client.failing, client.during_image = "", cancel.set
            try:
                session.open(cancel, status)
                raise AssertionError("The session opened")
            except MedMLXError as error:
                self.assertEqual(isinstance(error, MedMLXCancelledError), stop)
            self.assertTrue(not session.is_open)
            self.assertEqual(client.calls[-1], "close")

        client, cancel = _FakeClient(), threading.Event()
        session = InteractiveSession(client, "nninteractive", "nninteractive", {}, "out")
        session.open(cancel, status)
        session.predict(point(1, 1, 1), cancel, status)
        two = replace(point(1, 1, 1), points=((1, 1, 1, 1), (2, 2, 2, 1)))
        session.predict(two, cancel, status)
        self.assertEqual(client.calls, ["open", "set_image", "add_prompt", "add_prompt"])
        # A new object that repeats the old prompts still starts from nothing.
        client.calls.clear()
        session.reset()
        three = replace(two, points=(*two.points, (3, 3, 3, 1)))
        session.predict(three, cancel, status)
        self.assertEqual(client.calls, ["reset", "set_image", "refine"])
        session.close()

        # MedSAM2 can start from a mask alone.
        client = _FakeClient()
        image: dict[str, object] = {"image_path": "ct.nii", "prompt_mask_path": "mask.nii"}
        session = InteractiveSession(client, "medsam2", "medsam2", image, "out", {"frame_index": 4})
        session.open(cancel, status)
        session.predict(Prompts((10, 8, 6)), cancel, status)
        self.assertEqual(client.arguments["frame_index"], 4)
        self.assertEqual(client.arguments["prompt_mask_path"], "mask.nii")
        session.close()

    def test_MedMLXPanel(self) -> None:
        """Live predictions follow the Output menu, and closing the scene drops a session."""
        mask = np.zeros((6, 8, 10), dtype=np.uint8)
        mask[1:3, 2:5, 3:9] = 1
        volume = self._obliqueVolume(mask)
        parent = qt.QWidget()
        qt.QVBoxLayout(parent)
        panel = _TestPanel(parent)
        client = _FakeClient()
        with tempfile.TemporaryDirectory(prefix="medmlx-test-") as scratch:
            path = MedMLXLogic.exportVolume(volume, Path(scratch) / "mask.nii")
            client.result = JobResult(
                {"mask": str(path)},
                {"mask": {"kind": "label_map", "labels": [{"value": 1, "name": "target"}]}},
            )
            panel.setup()
            try:
                panel.checkOutputs(self, client, volume, Path(scratch) / "live")
                panel.checkSceneClose(self, client, volume, Path(scratch) / "closing")
            finally:
                panel.cleanup()
                parent.deleteLater()


def _write_array(path: Path, array: NDArray[np.generic]) -> None:
    with path.open("wb") as stream:
        np.lib.format.write_array(stream, array)


def _write_archive(path: Path, **arrays: NDArray[np.generic]) -> None:
    """Write the arrays as ``np.savez`` does."""
    with zipfile.ZipFile(path, "w") as archive:
        for name, array in arrays.items():
            with archive.open(f"{name}.npy", "w") as stream:
                np.lib.format.write_array(stream, array)


class _FakeClient(McpHttpClient):
    """Answers session calls without a server, and records them."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []
        self.arguments: dict[str, object] = {}
        self.failing = ""
        self.during_image: Callable[[], None] = lambda: None
        self.opening = threading.Event()
        self.proceed = threading.Event()
        self.proceed.set()
        self.result = JobResult({}, {})

    def model_readiness(
        self,
        model_ids: Sequence[str] | None = None,
        *,
        full: bool = True,
        timeout: float = 60.0,
    ) -> dict[str, ModelReadinessInfo]:
        return {}

    def open_session(
        self,
        model_id: str,
        preparation: Mapping[str, object] | None = None,
        *,
        idle_timeout_seconds: float = 300.0,
        timeout: float = 300.0,
    ) -> SessionInfo:
        self.calls.append("open")
        self.opening.set()
        self.proceed.wait(10.0)
        return SessionInfo("session", "job", model_id, (), 0.0, idle_timeout_seconds)

    def session_step(
        self,
        session_id: str,
        method: str = "run",
        arguments: Mapping[str, object] | None = None,
        *,
        timeout: float = 300.0,
    ) -> JobResult:
        self.calls.append(method)
        self.arguments = dict(arguments or {})
        if method == self.failing:
            raise MedMLXError("The image is not readable.")
        if method == "set_image":
            self.during_image()
        return self.result

    def close_session(self, session_id: str, *, timeout: float = 30.0) -> None:
        self.calls.append("close")


class _TestPanel(MedMLXWidget):
    """A panel of its own, which never looks for an install or a server."""

    def resourcePath(self, filename: str) -> str:
        return str(Path(__file__).parent / "Resources" / filename)  # Slicer looks up the class

    def _check(self) -> None:
        pass

    def _startServer(self) -> None:
        pass

    def _loadReadiness(self, model_ids: list[str] | None) -> None:
        pass

    def _wait(self) -> None:
        deadline = time.monotonic() + 10.0
        while self._busy and time.monotonic() < deadline:
            slicer.app.processEvents()
        assert not self._busy

    def _hold(
        self, client: _FakeClient, volume: slicer.vtkMRMLScalarVolumeNode, folder: Path
    ) -> InteractiveSession:
        """Set up a session the way ``onToggleSession`` does."""
        folder.mkdir()
        details = parse_model_details({"id": "nninteractive", "parameters": []})
        session = InteractiveSession(client, details.id, details.id, {}, str(folder / "output"))
        self._session, self._liveVolume = session, volume
        self._livePrepared = PreparedRun(details, {}, folder, volume, {}, frozenset())
        return session

    def checkOutputs(
        self,
        test: MedMLXTest,
        client: _FakeClient,
        volume: slicer.vtkMRMLScalarVolumeNode,
        folder: Path,
    ) -> None:
        session = self._hold(client, volume, folder)
        session.open(threading.Event(), self._status)
        self._markups.place("positive")
        node = self._markups.node("positive")
        assert node is not None
        x, y, z = volume.GetOrigin()
        node.AddControlPointWorld(x, y, z)
        outputs = [
            slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", f"Output {n}")
            for n in (1, 2)
        ]
        for output in outputs:
            output.CreateDefaultDisplayNodes()
            output.GetSegmentation().AddEmptySegment("", "target")
        for output, replacing in zip(outputs, (False, True)):
            self.outputSelector.setCurrentNode(output)
            self.replaceCheck.setChecked(replacing)
            for _ in range(2):  # the second prediction updates the same object
                self._predict()
                self._wait()
        names = [sorted(segment_names(output).values()) for output in outputs]
        test.assertEqual(names, [["object_1", "target"], ["object_1"]])
        self._endSession()
        self._markups.clear()

    def checkSceneClose(
        self,
        test: MedMLXTest,
        client: _FakeClient,
        volume: slicer.vtkMRMLScalarVolumeNode,
        folder: Path,
    ) -> None:
        session = self._hold(client, volume, folder)
        client.calls.clear()
        client.opening.clear()
        client.proceed.clear()
        self._openSession(session)
        assert client.opening.wait(10.0)
        slicer.mrmlScene.Clear(0)
        test.assertTrue(not folder.exists())
        client.proceed.set()
        self._wait()
        test.assertEqual(client.calls, ["open", "close"])
        test.assertTrue(self._session is None and not session.is_open)
        test.assertTrue("loaded" not in self.runStatus.text)
