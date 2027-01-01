"""Point, box and scribble prompts from Markups, and live sessions that reuse loaded weights.

``PromptMarkups`` reads the MRML scene and belongs on the main thread. ``InteractiveSession``
talks to the server and belongs on a worker thread. ``Prompts`` passes between them as plain
voxel indices, so the two never share scene objects.
"""

from __future__ import annotations

import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, TypeVar

import slicer

from MedMLXLib.client import (
    JobResult,
    McpHttpClient,
    MedMLXCancelledError,
    MedMLXError,
    SessionInfo,
    medsam2_prompt_args,
    nninteractive_batch_args,
    nninteractive_box_args,
    nninteractive_point_args,
    sam3_prompt_args,
    vista3d_prompt_args,
)
from MedMLXLib.slicer_io import Bounds, roi_ijk_bounds, world_to_ijk

if TYPE_CHECKING:
    from MedMLXLib.client import Status

T = TypeVar("T")

Point = tuple[int, int, int, int]
"""Voxel I, J, K and a label: 1 includes, 0 excludes."""

# Arguments of each runner's loader. The others belong to a single prediction.
_LOAD_ARGUMENTS: dict[str, frozenset[str]] = {
    "nninteractive": frozenset({"weights_path", "do_autozoom", "precision"}),
    "medsam2": frozenset({"weights_path", "checkpoint_name", "apply_postprocessing", "precision"}),
    "vista3d": frozenset({"weights_path", "precision"}),
    "sam3": frozenset({"weights_path", "precision", "mode", "interactive_weights_path"}),
}


@dataclass(frozen=True)
class Prompts:
    """One object's prompts in voxel indices of the exported image."""

    dimensions: tuple[int, int, int]
    points: tuple[Point, ...] = ()
    box: Bounds | None = None
    frame_index: int = 0
    scribbles: tuple[tuple[str, int], ...] = ()
    """Label map files on the image's grid, each with label 1 or 0."""
    initial_mask: str = ""
    """A mask file for nnInteractive to start from, in a live session."""

    @property
    def empty(self) -> bool:
        return not (self.points or self.box or self.scribbles)

    def within(self, crop: Bounds) -> Prompts:
        """The same prompts counted from the corner of a cropped export."""
        i0, j0, k0 = (start for start, _ in crop)
        dimensions = (crop[0][1] - i0, crop[1][1] - j0, crop[2][1] - k0)
        points = tuple((i - i0, j - j0, k - k0, label) for i, j, k, label in self.points)
        inside = all(
            0 <= value < size for point in points for value, size in zip(point, dimensions)
        )
        box: Bounds | None = None
        if self.box is not None:
            ranges = [
                (max(start - low, 0), min(stop, high) - low)
                for (start, stop), (low, high) in zip(self.box, crop)
            ]
            inside = inside and all(start < stop for start, stop in ranges)
            box = (ranges[0], ranges[1], ranges[2])
        if not inside:
            raise MedMLXError("A prompt lies outside the crop ROI. Move it, or clear the ROI.")
        return replace(
            self,
            dimensions=dimensions,
            points=points,
            box=box,
            frame_index=self.frame_index - k0,
        )


# ---------------------------------------------------------------------- arguments


def red_slice(volume_node: slicer.vtkMRMLScalarVolumeNode) -> tuple[int, int]:
    """The volume axis that the red view looks along, and the voxel index it shows."""
    node = slicer.mrmlScene.GetSingletonNode("Red", "vtkMRMLSliceNode")
    if node is None:
        return 2, volume_node.GetImageData().GetDimensions()[2] // 2
    return viewed_slice(volume_node, node)


def viewed_slice(
    volume_node: slicer.vtkMRMLScalarVolumeNode, node: slicer.vtkMRMLSliceNode
) -> tuple[int, int]:
    """The volume axis that a slice view looks along, and the voxel index it shows."""
    dimensions = volume_node.GetImageData().GetDimensions()
    matrix = node.GetSliceToRAS()
    center = [matrix.GetElement(row, 3) for row in range(3)]
    ahead = [center[row] + matrix.GetElement(row, 2) for row in range(3)]
    start, stop = world_to_ijk(volume_node, center), world_to_ijk(volume_node, ahead)
    spacing = volume_node.GetSpacing()
    axis = max(range(3), key=lambda n: abs(stop[n] - start[n]) * spacing[n])
    return axis, min(max(round(start[axis]), 0), dimensions[axis] - 1)


def current_frame(volume_node: slicer.vtkMRMLScalarVolumeNode) -> int:
    """The K slice at the center of the red view."""
    dimensions = volume_node.GetImageData().GetDimensions()
    node = slicer.mrmlScene.GetSingletonNode("Red", "vtkMRMLSliceNode")
    if node is None:
        return dimensions[2] // 2
    matrix = node.GetSliceToRAS()
    k = world_to_ijk(volume_node, [matrix.GetElement(row, 3) for row in range(3)])[2]
    return min(max(round(k), 0), dimensions[2] - 1)


def _flat_box(bounds: Bounds, axis: int, index: int) -> Bounds:
    """Reduce a box to one slice, the only kind nnInteractive accepts."""
    if any(stop - start == 1 for start, stop in bounds):
        return bounds
    start, stop = bounds[axis]
    flat = index if start <= index < stop else (start + stop - 1) // 2
    ranges = list(bounds)
    ranges[axis] = (flat, flat + 1)
    return ranges[0], ranges[1], ranges[2]


def prompt_arguments(kind: str, prompts: Prompts) -> dict[str, object]:
    """Runner arguments for all prompts at once."""
    if prompts.empty:
        return {}
    box = prompts.box
    if kind == "nninteractive":
        boxes = () if box is None else ((*box, 1),)
        return nninteractive_batch_args(prompts.points, boxes, prompts.scribbles)
    if kind == "vista3d":
        if not prompts.points:
            raise MedMLXError("This model takes points, not boxes. Add a point.")
        return vista3d_prompt_args(prompts.points)
    if kind == "medsam2":
        return medsam2_prompt_args(
            points_xy=[(i, j, label) for i, j, _, label in prompts.points],
            box_xyxy=None if box is None else (box[0][0], box[1][0], box[0][1] - 1, box[1][1] - 1),
            frame_index=prompts.frame_index,
        )
    if kind == "sam3":
        width, height, _ = prompts.dimensions
        return sam3_prompt_args(
            width=width,
            height=height,
            # Fractions measure from the image edge, half a pixel before the first center.
            points_xy=[(i + 0.5, j + 0.5, bool(label)) for i, j, _, label in prompts.points],
            box_xyxy=None if box is None else (box[0][0], box[1][0], box[0][1], box[1][1]),
        )
    raise MedMLXError(f"Unknown prompt type {kind!r}.")


# ---------------------------------------------------------------------- markups


class PromptMarkups:
    """The green, red and yellow Markups that hold one object's prompts."""

    _STYLES = (
        ("positive", "vtkMRMLMarkupsFiducialNode", "MedMLX include", (0.2, 0.8, 0.3)),
        ("negative", "vtkMRMLMarkupsFiducialNode", "MedMLX exclude", (0.95, 0.25, 0.2)),
        ("box", "vtkMRMLMarkupsROINode", "MedMLX box", (1.0, 0.8, 0.1)),
    )

    def __init__(self, on_change: Callable[[], None] | None = None) -> None:
        self._on_change = on_change
        self._nodes: dict[str, slicer.vtkMRMLMarkupsNode] = {}
        self._observers: dict[str, list[int]] = {}
        self.pinned_frame: int | None = None

    def node(self, kind: str) -> slicer.vtkMRMLMarkupsNode | None:
        """The ``positive``, ``negative`` or ``box`` node, unless the user deleted it."""
        node = self._nodes.get(kind)
        if node is not None and not slicer.mrmlScene.IsNodePresent(node):
            self._release(kind)
            return None
        return node

    def _release(self, kind: str) -> None:
        """Stop following a node. Undo or other code can keep a removed node alive."""
        node = self._nodes.pop(kind, None)
        for tag in self._observers.pop(kind, []):
            if node is not None:
                node.RemoveObserver(tag)

    def _create(self, kind: str) -> slicer.vtkMRMLMarkupsNode:
        _, class_name, name, color = next(style for style in self._STYLES if style[0] == kind)
        if kind == "box":
            node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsROINode", name)
        else:
            node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", name)
        assert node.IsA(class_name)
        node.SetSaveWithScene(False)  # prompts belong to one session
        node.CreateDefaultDisplayNodes()
        display = node.GetDisplayNode()
        display.SetColor(*color)
        display.SetSelectedColor(*color)
        display.SetPointLabelsVisibility(False)
        if kind == "box":
            display.SetPropertiesLabelVisibility(False)
            display.SetFillVisibility(False)
        else:
            display.SetGlyphScale(2.0)
        self._nodes[kind] = node
        self._observers[kind] = [
            node.AddObserver(event, self._changed)
            for event in (
                slicer.vtkMRMLMarkupsNode.PointPositionDefinedEvent,
                slicer.vtkMRMLMarkupsNode.PointEndInteractionEvent,
                slicer.vtkMRMLMarkupsNode.PointRemovedEvent,
            )
        ]
        return node

    def _changed(self, _caller: object, _event: str) -> None:
        if self._on_change is not None:
            self._on_change()

    def place(self, kind: str, *, persistent: bool = True) -> None:
        """Let the user click points, or drag one box, in the slice views."""
        class_name = next(style[1] for style in self._STYLES if style[0] == kind)
        node = self.node(kind) or self._create(kind)
        if kind == "box":
            node.RemoveAllControlPoints()
            persistent = False
        # The Markups logic's StartPlaceMode always places points, whatever node is active.
        logic = slicer.app.applicationLogic()
        selection, interaction = logic.GetSelectionNode(), logic.GetInteractionNode()
        selection.SetReferenceActivePlaceNodeClassName(class_name)
        selection.SetActivePlaceNodeID(node.GetID())
        interaction.SetPlaceModePersistence(int(persistent))
        interaction.SetCurrentInteractionMode(interaction.Place)

    @staticmethod
    def stop_placing() -> None:
        """Return the mouse to its normal mode."""
        node = slicer.app.applicationLogic().GetInteractionNode()
        node.SwitchToViewTransformMode()

    def counts(self) -> tuple[int, int, bool]:
        """Numbers of include and exclude points, and whether there is a box."""
        positive, negative = (
            node.GetNumberOfDefinedControlPoints() if (node := self.node(kind)) else 0
            for kind in ("positive", "negative")
        )
        return positive, negative, self.box() is not None

    def box(self) -> slicer.vtkMRMLMarkupsROINode | None:
        """The box, once it has an area."""
        node = self.node("box")
        if node is None or not isinstance(node, slicer.vtkMRMLMarkupsROINode):
            return None
        drawn = node.GetNumberOfDefinedControlPoints() > 0
        return node if drawn and sum(size > 0 for size in node.GetSize()) >= 2 else None

    def _points(
        self, kind: str, label: int, volume_node: slicer.vtkMRMLScalarVolumeNode
    ) -> list[Point]:
        node = self.node(kind)
        if node is None:
            return []
        dimensions = volume_node.GetImageData().GetDimensions()
        points: list[Point] = []
        for index in range(node.GetNumberOfControlPoints()):
            defined = slicer.vtkMRMLMarkupsNode.PositionDefined
            if node.GetNthControlPointPositionStatus(index) != defined:
                continue  # the preview point that follows the mouse
            world = [0.0, 0.0, 0.0]
            node.GetNthControlPointPositionWorld(index, world)
            i, j, k = (round(value) for value in world_to_ijk(volume_node, world))
            if not (0 <= i < dimensions[0] and 0 <= j < dimensions[1] and 0 <= k < dimensions[2]):
                raise MedMLXError(f"A point lies outside {volume_node.GetName()}. Move it inside.")
            points.append((i, j, k, label))
        return points

    def collect(self, volume_node: slicer.vtkMRMLScalarVolumeNode, kind: str) -> Prompts:
        """Read the prompts on ``volume_node``'s voxel grid.

        MedSAM2 takes prompts on one slice: the pinned one, the slice that holds the points,
        or the slice in the red view.
        """
        points = [
            *self._points("positive", 1, volume_node),
            *self._points("negative", 0, volume_node),
        ]
        roi = self.box()
        box = None if roi is None else roi_ijk_bounds(volume_node, roi)
        frame = 0
        if kind == "medsam2":
            frames = {point[2] for point in points}
            if self.pinned_frame is not None:
                frame = self.pinned_frame
            elif len(frames) == 1:
                frame = next(iter(frames))
            else:
                frame = current_frame(volume_node)
            if frames - {frame}:
                raise MedMLXError(
                    f"MedSAM2 takes prompts on one slice. Move every point to slice {frame + 1}, "
                    "or reset the prompts."
                )
            if box is not None and not box[2][0] <= frame < box[2][1]:
                raise MedMLXError(
                    f"The box does not cross slice {frame + 1}. Draw it on that slice."
                )
        elif kind == "nninteractive" and box is not None:
            box = _flat_box(box, *red_slice(volume_node))
        return Prompts(
            volume_node.GetImageData().GetDimensions(), tuple(points), box, frame_index=frame
        )

    def show(self, visible: bool) -> None:
        """Show or hide the prompts in the views."""
        for kind, _, _, _ in self._STYLES:
            node = self.node(kind)
            if node is not None:
                node.GetDisplayNode().SetVisibility(visible)

    def clear(self) -> None:
        """Delete all prompts and leave place mode, without reporting a change."""
        callback, self._on_change = self._on_change, None
        try:
            self.stop_placing()
            self.pinned_frame = None
            for kind, _, _, _ in self._STYLES:
                node = self.node(kind)
                if node is not None:
                    self._release(kind)
                    slicer.mrmlScene.RemoveNode(node)
        finally:
            self._on_change = callback


# ---------------------------------------------------------------------- session

_active_lock = threading.Lock()
_active: list[InteractiveSession] = []
_CLOSE_SECONDS = 15.0
_closed_at = -_CLOSE_SECONDS


def after_close(call: Callable[[], T], cancel: threading.Event) -> T:
    """Run ``call``, and try again while a session closed just now still holds the server.

    Sessions close in the background, so the next run can arrive before the model is gone.
    Another program's run is reported at once.
    """
    while True:
        try:
            return call()
        except MedMLXError as error:
            busy = str(error).lower().startswith("busy")
            if not busy or time.monotonic() - _closed_at > _CLOSE_SECONDS or cancel.wait(0.25):
                raise


def close_active_session() -> None:
    """Close the live session, if any. MedMLX runs one model at a time on a Mac."""
    with _active_lock:
        sessions = _active[:]
        _active.clear()
    for session in sessions:
        session.close()


class InteractiveSession:
    """One promptable model kept loaded on the server for one image.

    Only the newest session stays open, whether the module or the Segment Editor started it.
    Call from a worker thread. ``cancel`` is the exception and works from any thread.
    """

    def __init__(
        self,
        client: McpHttpClient,
        model_id: str,
        kind: str,
        image_arguments: Mapping[str, object],
        output_dir: str,
        options: Mapping[str, object] | None = None,
    ) -> None:
        self._client = client
        self._kind = kind
        self._image = dict(image_arguments)
        self._output_dir = output_dir
        load = _LOAD_ARGUMENTS[kind]
        given = dict(options or {})
        self._load = {name: value for name, value in given.items() if name in load}
        self._step = {name: value for name, value in given.items() if name not in load}
        if kind == "sam3" and "prompt" not in given:
            self._load["mode"] = "interactive"  # text needs the grounding mode
        self._info: SessionInfo | None = None
        self._applied: Counter[tuple[object, ...]] = Counter()
        self._initial_mask = ""
        self._stops = 0  # calls to close or cancel
        self._resets = 0  # objects finished so far
        # The object whose prompts the model holds. None while that is uncertain.
        self._synced: int | None = None
        self.model_id = model_id

    @property
    def is_open(self) -> bool:
        return self._info is not None

    def open(self, cancel: threading.Event, on_status: Status) -> None:
        """Download missing weights, load the model and give it the image."""
        close_active_session()
        stops = self._stops
        # Opening blocks without progress, so download first where it can be cancelled.
        readiness = self._client.model_readiness([self.model_id]).get(self.model_id)
        if readiness is not None and readiness.weights_source == "download":
            on_status("Downloading weights", None)
            self._client.setup_model(self.model_id, cancel, on_status)
        if cancel.is_set():
            raise MedMLXCancelledError("Cancelled")
        on_status("Loading the model", None)
        info = after_close(lambda: self._client.open_session(self.model_id, self._load), cancel)
        # Until the session is registered, nothing else can close it.
        try:
            if cancel.is_set():
                raise MedMLXCancelledError("Cancelled")
            self._applied.clear()
            self._synced = self._resets
            if self._kind == "nninteractive":
                self._client.session_step(info.session_id, "set_image", self._image_arguments())
            with _active_lock:
                if cancel.is_set() or self._stops != stops:
                    raise MedMLXCancelledError("Cancelled")
                self._info = info
                _active.append(self)
        except BaseException:
            with suppress(MedMLXError):
                self._client.close_session(info.session_id)
            raise

    def _call(self, method: str, arguments: Mapping[str, object]) -> JobResult:
        if self._info is None:
            raise MedMLXError("The live session has ended. Start it again.")
        return self._client.session_step(self._info.session_id, method, dict(arguments))

    def _image_arguments(self) -> dict[str, object]:
        """Arguments of nnInteractive's ``set_image``, with the object's starting mask."""
        mask = {"initial_mask_path": self._initial_mask} if self._initial_mask else {}
        return {**self._image, **mask}

    def _restart(self) -> None:
        """Make nnInteractive forget the object. It keeps the image it already prepared."""
        self._applied.clear()
        self._call("reset", {})
        self._call("set_image", self._image_arguments())

    def predict(self, prompts: Prompts, cancel: threading.Event, on_status: Status) -> JobResult:
        """Segment with the current prompts, and reopen a session that timed out."""
        given = self._step.keys() | self._image.keys()
        if prompts.empty and not given & {"prompt", "prompt_mask_path"}:
            raise MedMLXError("Add a point or a box first.")
        on_status("Predicting", None)
        try:
            return self._predict(prompts)
        except MedMLXError as error:
            text = str(error).lower()
            if "unknown_session" not in text and "session is closed" not in text:
                raise
        self._forget()
        self.open(cancel, on_status)
        return self._predict(prompts)

    def _predict(self, prompts: Prompts) -> JobResult:
        if self._kind != "nninteractive":
            arguments = {**self._step, **self._image, **prompt_arguments(self._kind, prompts)}
            return self._call(
                "run", {**arguments, "output_dir": self._output_dir, "overwrite": True}
            )
        # The model remembers earlier prompts. Send the new ones, or all of them again
        # when the user moved or deleted one.
        wanted: Counter[tuple[object, ...]] = Counter(
            [("point", *point) for point in prompts.points]
            + ([("box", *prompts.box)] if prompts.box else [])
            + [("scribble", *scribble) for scribble in prompts.scribbles]
        )
        current = self._resets
        changed = prompts.initial_mask != self._initial_mask or self._synced != current
        self._initial_mask = prompts.initial_mask
        self._synced = None  # a step that fails can still have reached the model
        if changed or self._applied - wanted or self._applied == wanted:
            self._restart()
        added = wanted - self._applied
        points = [point for point in prompts.points if ("point", *point) in added]
        box = prompts.box if prompts.box and ("box", *prompts.box) in added else None
        scribbles = [item for item in prompts.scribbles if ("scribble", *item) in added]
        if len(points) == 1 and box is None and not scribbles:
            i, j, k, label = points[0]
            arguments = nninteractive_point_args((i, j, k), bool(label), self._output_dir)
            result = self._call("add_prompt", arguments)
        elif box is not None and not points and not scribbles:
            lower = [start for start, _ in box]
            upper = [stop - 1 for _, stop in box]
            arguments = nninteractive_box_args(lower, upper, True, self._output_dir)
            result = self._call("add_prompt", arguments)
        else:
            boxes = () if box is None else ((*box, 1),)
            arguments = nninteractive_batch_args(points, boxes, scribbles)
            result = self._call(
                "refine", {**arguments, "output_dir": self._output_dir, "overwrite": True}
            )
        self._applied, self._synced = wanted, current
        return result

    def reset(self) -> None:
        """Start a new object on the same image. The next prediction clears the model first.

        This sends nothing, so it also works from the main thread.
        """
        self._resets += 1

    def cancel(self) -> None:
        """Stop the worker, even in the middle of a prediction."""
        self._stops += 1
        info = self._info
        self._forget()
        if info is not None:
            with suppress(MedMLXError):
                self._client.call_tool("cancel_job", {"job_id": info.job_id})

    def _forget(self) -> None:
        global _closed_at
        if self._info is not None:
            _closed_at = time.monotonic()
        self._info = None
        self._applied.clear()
        with _active_lock:
            if self in _active:
                _active.remove(self)

    def close(self) -> None:
        """Unload the model. A session that already expired needs nothing."""
        self._stops += 1
        info = self._info
        self._forget()
        if info is not None:
            with suppress(MedMLXError):
                self._client.close_session(info.session_id)
