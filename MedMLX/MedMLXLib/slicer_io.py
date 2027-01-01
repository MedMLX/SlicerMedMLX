"""Move volumes, masks and other MedMLX files between the MRML scene and disk.

Everything here runs on Slicer's main thread. There are no widgets, so scripts and the
Segment Editor effect use the same functions as the module panel.

Exports write local coordinates and ignore the parent transform. Imports put the volume's
parent transform back, so results stay aligned with the volume they came from.
"""

from __future__ import annotations

import csv
import math
import zipfile
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import slicer
import vtk

from MedMLXLib.client import (
    LabelInfo,
    MaskArtifact,
    MedMLXError,
    RunArtifacts,
    color_for_label,
    parse_detections_file,
)
from MedMLXLib.colors import anatomical_color, terminology_for_label
from MedMLXLib.models import pet_suv_warning

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from MedMLXLib.client import DetectionBox
    from MedMLXLib.colors import TerminologyInfo

Bounds = tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
"""Half-open voxel ranges along I, J and K."""

_TERMINOLOGY_CONTEXT = "Segmentation category and type - 3D Slicer General Anatomy list"
_REGION_CONTEXT = "Anatomic codes - DICOM master list"

# Segment tags and node attributes that say which run wrote them.
_MODEL_TAG = "MedMLX.Model"
_ROLE_TAG = "MedMLX.Role"
_SOURCE_ATTRIBUTE = "MedMLX.SourceVolumeID"
_MODEL_ATTRIBUTE = "MedMLX.ModelID"
_ROLE_ATTRIBUTE = "MedMLX.Role"


@dataclass
class ImportSummary:
    """Nodes added to the scene by one run."""

    segmentation: slicer.vtkMRMLSegmentationNode | None = None
    segments: int = 0
    secondary_segmentations: list[slicer.vtkMRMLSegmentationNode] = field(
        default_factory=lambda: []
    )
    volumes: list[slicer.vtkMRMLScalarVolumeNode] = field(default_factory=lambda: [])
    transforms: list[slicer.vtkMRMLTransformNode] = field(default_factory=lambda: [])
    tables: list[slicer.vtkMRMLTableNode] = field(default_factory=lambda: [])
    detections: int | None = None
    report_text: str = ""

    def describe(self) -> str:
        """Count what was imported, for example ``3 segments, 1 table``."""
        counts = (
            (self.segments, "segment"),
            (len(self.secondary_segmentations), "extra segmentation"),
            (len(self.volumes), "volume"),
            (len(self.transforms), "transform"),
            (len(self.tables), "table"),
            (self.detections or 0, "detection"),
        )
        return ", ".join(
            f"{count} {noun}" if count == 1 else f"{count} {noun}s"
            for count, noun in counts
            if count
        )


# ---------------------------------------------------------------------- geometry


def is_single_slice_volume(volume_node: slicer.vtkMRMLScalarVolumeNode) -> bool:
    """Whether the volume is one grayscale or color image."""
    image = volume_node.GetImageData()
    return bool(image) and image.GetDimensions()[2] == 1


def world_to_ijk(
    volume_node: slicer.vtkMRMLScalarVolumeNode, point: Sequence[float]
) -> tuple[float, float, float]:
    """Convert world RAS to continuous voxel indices, through the volume's parent transform."""
    to_local = vtk.vtkGeneralTransform()
    slicer.vtkMRMLTransformNode.GetTransformBetweenNodes(
        None, volume_node.GetParentTransformNode(), to_local
    )
    local = to_local.TransformPoint((point[0], point[1], point[2]))
    matrix = vtk.vtkMatrix4x4()
    volume_node.GetRASToIJKMatrix(matrix)
    i, j, k, _ = matrix.MultiplyPoint((*local, 1.0))
    return i, j, k


def roi_ijk_bounds(
    volume_node: slicer.vtkMRMLScalarVolumeNode, roi_node: slicer.vtkMRMLMarkupsROINode
) -> Bounds:
    """Voxels that an ROI touches, clipped to the volume.

    A rotated ROI gives the smallest voxel box around it, because the crop follows the
    volume's own axes and never resamples.
    """
    size = roi_node.GetSize()
    if roi_node.GetNumberOfDefinedControlPoints() < 1 or not any(size):
        raise MedMLXError(f"Place {roi_node.GetName()} in a slice view first.")
    matrix = roi_node.GetObjectToWorldMatrix()
    corners: list[tuple[float, float, float]] = []
    for x in (-0.5, 0.5):
        for y in (-0.5, 0.5):
            for z in (-0.5, 0.5):
                world = matrix.MultiplyPoint((x * size[0], y * size[1], z * size[2], 1.0))
                corners.append(world_to_ijk(volume_node, world))
    ranges: list[tuple[int, int]] = []
    for axis, count in enumerate(volume_node.GetImageData().GetDimensions()):
        # Voxel n covers n - 0.5 to n + 0.5. Rounding absorbs floating-point noise at edges.
        low = round(min(corner[axis] for corner in corners), 6)
        high = round(max(corner[axis] for corner in corners), 6)
        start = max(math.floor(low + 0.5), 0)
        stop = min(max(math.ceil(high - 0.5), math.floor(low + 0.5)) + 1, count)
        if start >= stop:
            raise MedMLXError(f"{roi_node.GetName()} does not overlap {volume_node.GetName()}.")
        ranges.append((start, stop))
    return ranges[0], ranges[1], ranges[2]


def source_slices_reversed(volume_node: slicer.vtkMRMLScalarVolumeNode) -> bool:
    """Check whether Slicer reversed a local NIfTI's K axis on load."""
    storage = volume_node.GetStorageNode()
    filename = storage.GetFullNameFromFileName() if storage else None
    if not filename or not filename.lower().endswith((".nii", ".nii.gz")):
        return False
    if not Path(filename).is_file():
        return False
    import SimpleITK as sitk

    current = vtk.vtkMatrix4x4()
    volume_node.GetIJKToRASMatrix(current)
    if not volume_node.IsIJKCoordinateSystemRightHanded(current):
        return False
    reader = sitk.ImageFileReader()
    reader.SetImageIO("NiftiImageIO")
    reader.SetFileName(filename)
    try:
        reader.ReadImageInformation()
    except RuntimeError:
        return False  # The in-memory volume is still usable.
    size = reader.GetSize()
    image = volume_node.GetImageData()
    if not image or len(size) != 3 or size[2] < 2 or size != image.GetDimensions():
        return False

    # Compare the reversed file grid in local RAS to the current scene grid.
    # A crop, resample or changed orientation must keep the scene's geometry.
    direction, spacing, origin = reader.GetDirection(), reader.GetSpacing(), reader.GetOrigin()
    for row, sign in enumerate((-1, -1, 1)):  # LPS to RAS
        i, j, k = (sign * direction[3 * row + axis] * spacing[axis] for axis in range(3))
        expected = (i, j, -k, sign * origin[row] + (size[2] - 1) * k)
        for col, value in enumerate(expected):
            if not math.isclose(current.GetElement(row, col), value, rel_tol=1e-6, abs_tol=1e-5):
                return False
    return True


# ---------------------------------------------------------------------- export


def _cropped_copy(
    volume_node: slicer.vtkMRMLScalarVolumeNode, bounds: Bounds
) -> slicer.vtkMRMLScalarVolumeNode:
    """Copy a voxel box to a volume outside the scene, with its origin at the box corner."""
    (i0, i1), (j0, j1), (k0, k1) = bounds
    copy = slicer.vtkMRMLScalarVolumeNode()
    voxels = slicer.util.arrayFromVolume(volume_node)[k0:k1, j0:j1, i0:i1]
    slicer.util.updateVolumeFromArray(copy, np.ascontiguousarray(voxels))
    matrix = vtk.vtkMatrix4x4()
    volume_node.GetIJKToRASMatrix(matrix)
    corner = matrix.MultiplyPoint((float(i0), float(j0), float(k0), 1.0))
    for row in range(3):
        matrix.SetElement(row, 3, corner[row])
    copy.SetIJKToRASMatrix(matrix)
    return copy


def _write_detached(volume: slicer.vtkMRMLScalarVolumeNode, path: Path) -> bool:
    writer = slicer.vtkMRMLVolumeArchetypeStorageNode()
    writer.SetFileName(str(path))
    writer.SetUseCompression(False)
    return bool(writer.WriteData(volume))


def _write_image(volume_node: slicer.vtkMRMLScalarVolumeNode, path: Path) -> None:
    """Write one frame as PNG or JPEG with VTK, top row first as in the source image."""
    frame = slicer.util.arrayFromVolume(volume_node)
    channels = frame.shape[3] if frame.ndim == 4 else 1
    if frame.shape[0] != 1 or channels not in (1, 3, 4):
        raise MedMLXError("Choose a single grayscale or RGB image for this model.")
    jpeg = path.suffix == ".jpg"
    if str(frame.dtype) not in (("uint8",) if jpeg else ("uint8", "uint16")):
        depth = "8-bit" if jpeg else "8-bit or 16-bit"
        raise MedMLXError(
            f"This model needs unsigned {depth} pixels. Convert the image with Cast Scalar Volume."
        )
    flip = vtk.vtkImageFlip()  # VTK writes the last row first
    flip.SetInputData(volume_node.GetImageData())
    flip.SetFilteredAxis(1)
    flip.Update()
    image = flip.GetOutput()
    if channels == 4:  # drop opacity
        color = vtk.vtkImageExtractComponents()
        color.SetInputData(image)
        color.SetComponents(0, 1, 2)
        color.Update()
        image = color.GetOutput()
    if jpeg:
        writer = vtk.vtkJPEGWriter()
        writer.SetQuality(100)
    else:
        writer = vtk.vtkPNGWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(image)
    writer.Write()


def export_volume(
    volume_node: slicer.vtkMRMLScalarVolumeNode,
    path: Path,
    *,
    reverse_slices: bool = False,
    roi_node: slicer.vtkMRMLMarkupsROINode | None = None,
    export_2d_format: str = "png",
) -> Path:
    """Write a volume for a model and return the path to pass to it.

    A ``.nii`` path writes the 3D volume. ``.png`` writes one image. With
    ``export_2d_format="jpeg_dir"``, any other path is a folder that receives the image
    as ``00000.jpg``.

    Cropping and restoring the file's slice order use a copy, so the scene stays
    unchanged and voxel edits are kept.
    """
    nifti = path.name.lower().endswith((".nii", ".nii.gz"))
    if not nifti and roi_node is not None:
        raise MedMLXError("Crop to ROI works with 3D volumes only.")
    if not nifti and export_2d_format == "jpeg_dir":
        path.mkdir(parents=True, exist_ok=True)
        written = path / "00000.jpg"
        _write_image(volume_node, written)
        succeeded = True
    elif not nifti:
        written, succeeded = path, True
        _write_image(volume_node, path)
    elif roi_node is None and not reverse_slices:
        written, succeeded = path, slicer.util.exportNode(volume_node, str(path))
    else:
        if roi_node is not None:
            copy = _cropped_copy(volume_node, roi_ijk_bounds(volume_node, roi_node))
        else:
            copy = slicer.vtkMRMLScalarVolumeNode()
            copy.CopyContent(volume_node, True)
        if reverse_slices:
            matrix = vtk.vtkMatrix4x4()
            copy.GetIJKToRASMatrix(matrix)
            copy.ReverseSliceOrder(copy.GetImageData(), matrix)
            copy.SetIJKToRASMatrix(matrix)
        written, succeeded = path, _write_detached(copy, path)
    if not succeeded or not written.is_file():
        raise MedMLXError(f"Slicer could not write {volume_node.GetName()} to {path}")
    return path


def export_voxels(
    voxels: Collection[tuple[int, int, int]],
    reference_volume: slicer.vtkMRMLScalarVolumeNode,
    path: Path,
) -> Path:
    """Write I, J, K voxels as a 0/1 mask on ``reference_volume``'s grid."""
    shape = slicer.util.arrayFromVolume(reference_volume).shape[:3]
    mask = np.zeros(shape, dtype=np.uint8)
    for i, j, k in voxels:
        mask[k, j, i] = 1
    return _write_mask(mask, reference_volume, path)


def _write_mask(
    mask: NDArray[np.uint8],
    reference_volume: slicer.vtkMRMLScalarVolumeNode,
    path: Path,
    bounds: Bounds | None = None,
) -> Path:
    """Write a K, J, I mask on ``reference_volume``'s grid, or only the voxels in ``bounds``."""
    volume = slicer.vtkMRMLScalarVolumeNode()
    slicer.util.updateVolumeFromArray(volume, mask)
    matrix = vtk.vtkMatrix4x4()
    reference_volume.GetIJKToRASMatrix(matrix)
    volume.SetIJKToRASMatrix(matrix)
    if bounds is not None:
        volume = _cropped_copy(volume, bounds)
    if not _write_detached(volume, path) or not path.is_file():
        raise MedMLXError(f"Slicer could not write a mask to {path}")
    return path


def segment_names(segmentation_node: slicer.vtkMRMLSegmentationNode) -> dict[str, str]:
    """Segment names by segment ID, in display order."""
    segmentation = segmentation_node.GetSegmentation()
    ids = [segmentation.GetNthSegmentID(n) for n in range(segmentation.GetNumberOfSegments())]
    return {segment_id: segmentation.GetSegment(segment_id).GetName() for segment_id in ids}


def export_segmentation_labelmap(
    segmentation_node: slicer.vtkMRMLSegmentationNode,
    reference_volume: slicer.vtkMRMLScalarVolumeNode,
    path: Path,
    *,
    segment_ids: Sequence[str] | None = None,
    label_values: Mapping[str, int] | None = None,
    roi_node: slicer.vtkMRMLMarkupsROINode | None = None,
) -> Path:
    """Write segments as one label map on ``reference_volume``'s voxel grid.

    Labels count from 1 in segment order. ``label_values`` assigns values by segment name
    instead, so two segmentations can share the same labels.
    """
    names = segment_names(segmentation_node)
    ids = list(names) if segment_ids is None else list(segment_ids)
    if not ids:
        raise MedMLXError(f"{segmentation_node.GetName()} has no segments.")
    labelmap = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", "MedMLXExport")
    try:
        if not slicer.vtkSlicerSegmentationsModuleLogic.ExportSegmentsToLabelmapNode(
            segmentation_node, ids, labelmap, reference_volume
        ):
            raise MedMLXError(f"Slicer could not export {segmentation_node.GetName()}.")
        if label_values is not None:
            lookup = np.zeros(len(ids) + 1, dtype=np.int16)
            for index, segment_id in enumerate(ids, start=1):
                lookup[index] = label_values[names[segment_id]]
            labels = cast("NDArray[np.int16]", slicer.util.arrayFromVolume(labelmap))
            slicer.util.updateVolumeFromArray(labelmap, lookup[labels])
        if roi_node is None:
            written = slicer.util.exportNode(labelmap, str(path))
        else:
            bounds = roi_ijk_bounds(reference_volume, roi_node)
            written = _write_detached(_cropped_copy(labelmap, bounds), path)
    finally:
        display = labelmap.GetDisplayNode()
        if display:  # Slicer makes a color table for each export
            slicer.mrmlScene.RemoveNode(display.GetColorNode())
        slicer.mrmlScene.RemoveNode(labelmap)
    if not written or not path.is_file():
        raise MedMLXError(f"Slicer could not write {segmentation_node.GetName()} to {path}")
    return path


def export_prompt_mask(
    segmentation_node: slicer.vtkMRMLSegmentationNode,
    reference_volume: slicer.vtkMRMLScalarVolumeNode,
    path: Path,
    *,
    frame: int | None = None,
    roi_node: slicer.vtkMRMLMarkupsROINode | None = None,
) -> int:
    """Write one slice of a segmentation as a 0/1 mask. Return that slice's index in the file.

    MedSAM2 starts from a mask on one slice and rejects voxels on any other. ``frame`` is the
    wanted slice of the volume. A mask drawn on a single slice needs no choice.
    """
    shape = slicer.util.arrayFromVolume(reference_volume).shape[:3]
    mask = np.zeros(shape, dtype=np.uint8)
    for segment_id in segment_names(segmentation_node):
        mask |= (
            slicer.util.arrayFromSegmentBinaryLabelmap(
                segmentation_node, segment_id, reference_volume
            )
            != 0
        ).astype(np.uint8)
    bounds = roi_ijk_bounds(reference_volume, roi_node) if roi_node is not None else None
    if bounds is not None:
        (i0, i1), (j0, j1), (k0, k1) = bounds
        inside = np.zeros_like(mask)
        inside[k0:k1, j0:j1, i0:i1] = mask[k0:k1, j0:j1, i0:i1]
        mask = inside
    slices = [k for k in range(shape[0]) if mask[k].any()]
    if not slices:
        raise MedMLXError(f"{segmentation_node.GetName()} is empty on this scan.")
    if len(slices) == 1:
        frame = slices[0]
    elif frame not in slices:
        raise MedMLXError(
            f"MedSAM2 starts from one slice of {segmentation_node.GetName()}. Show a slice "
            f"from {slices[0] + 1} to {slices[-1] + 1} that the mask covers in the red view."
        )
    mask[:frame] = 0
    mask[frame + 1 :] = 0
    _write_mask(mask, reference_volume, path, bounds)
    return frame - (bounds[2][0] if bounds is not None else 0)


def check_pet_suv(
    volume_node: slicer.vtkMRMLScalarVolumeNode, model_id: str, slot_key: str
) -> str | None:
    """Return a warning when a PET input looks like activity instead of SUV."""
    voxels = cast("NDArray[np.float64]", slicer.util.arrayFromVolume(volume_node))
    known = voxels[voxels == voxels]  # NaN differs from itself
    return pet_suv_warning(model_id, slot_key, float(known.max())) if known.size else None


# ---------------------------------------------------------------------- segmentations


def terminology_entry(info: TerminologyInfo) -> str:
    """Slicer's serialized form of a category, type and laterality.

    Laterality is the type's modifier. Slicer drops a region modifier without a region.
    """
    category = f"{info.scheme}^{info.category_code}^{info.category_meaning}"
    kind = f"{info.scheme}^{info.type_code}^{info.type_meaning}"
    side = (
        f"{info.scheme}^{info.laterality_code}^{info.laterality_meaning}"
        if info.laterality_code
        else "^^"
    )
    return "~".join((_TERMINOLOGY_CONTEXT, category, kind, side, _REGION_CONTEXT, "^^", "^^"))


def _tag_terminology(segment: slicer.vtkSegment, info: LabelInfo | None) -> None:
    # A Slicer built without Terminologies cannot show the codes, so leave its default tag.
    if (
        info is not None
        and info.terminology is not None
        and hasattr(slicer.modules, "terminologies")
    ):
        segment.SetTag(
            slicer.vtkSegment.GetTerminologyEntryTagName(), terminology_entry(info.terminology)
        )


def _new_segmentation(
    reference_volume: slicer.vtkMRMLScalarVolumeNode, name: str
) -> slicer.vtkMRMLSegmentationNode:
    segmentation = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", name)
    segmentation.CreateDefaultDisplayNodes()
    segmentation.SetAndObserveTransformNodeID(reference_volume.GetTransformNodeID())
    segmentation.SetReferenceImageGeometryParameterFromVolumeNode(reference_volume)
    return segmentation


def load_labelmap(
    mask_path: Path, reference_volume: slicer.vtkMRMLScalarVolumeNode
) -> slicer.vtkMRMLLabelMapVolumeNode:
    """Load a mask into the scene on ``reference_volume``'s coordinates.

    The caller removes the node. Image masks carry no patient coordinates, so only a mask
    with the source image's size can take its spacing, direction and origin.
    """
    try:
        labelmap = slicer.util.loadLabelVolume(str(mask_path), {"show": False})
    except RuntimeError as error:
        raise MedMLXError(str(error)) from error
    shape = slicer.util.arrayFromVolume(reference_volume).shape[:3]
    same_size = slicer.util.arrayFromVolume(labelmap).shape == shape
    if mask_path.suffix.lower() == ".png" and (shape[0] != 1 or not same_size):
        slicer.mrmlScene.RemoveNode(labelmap)
        raise MedMLXError("The mask dimensions do not match the input image.")
    if shape[0] == 1 and same_size:
        labelmap.CopyOrientation(reference_volume)
    # Export writes local coordinates. Slicer converts from the label map's
    # parent to the destination's parent during import, including on append.
    labelmap.SetAndObserveTransformNodeID(reference_volume.GetTransformNodeID())
    return labelmap


# VISTA3D marks voxels it did not look at, which can be most of a scan.
_NOT_STRUCTURES = frozenset({"background", "uncovered"})


def _add_labelmap_segments(
    mask_path: Path,
    labels: Mapping[int, LabelInfo],
    reference_volume: slicer.vtkMRMLScalarVolumeNode,
    segmentation: slicer.vtkMRMLSegmentationNode,
) -> None:
    """Import each label as a segment, with names and colors from a temporary color table."""
    labelmap = load_labelmap(mask_path, reference_volume)
    table = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLColorTableNode", "MedMLXLabels")
    try:
        voxels = cast("NDArray[np.int64]", slicer.util.arrayFromVolume(labelmap))
        for value, info in labels.items():
            if value and info.name.lower() in _NOT_STRUCTURES:
                voxels[voxels == value] = 0
        # Instance masks number their objects without declaring names.
        top = max(0, *labels, int(voxels.max()))
        table.SetTypeToUser()
        table.SetNumberOfColors(top + 1)
        table.SetColor(0, "Background", 0.0, 0.0, 0.0, 0.0)
        for value in range(1, top + 1):
            info = labels.get(value)
            red, green, blue = info.color if info else color_for_label(value)
            label = info.name if info else f"label_{value}"
            table.SetColor(value, label, red, green, blue, 1.0)
        labelmap.GetDisplayNode().SetAndObserveColorNodeID(table.GetID())
        if not slicer.vtkSlicerSegmentationsModuleLogic.ImportLabelmapToSegmentationNode(
            labelmap, segmentation
        ):
            raise MedMLXError(f"Slicer could not import {mask_path} as a segmentation")
    finally:
        slicer.mrmlScene.RemoveNode(labelmap)
        slicer.mrmlScene.RemoveNode(table)


def _add_mask_segment(
    mask: NDArray[np.bool_],
    name: str,
    color: tuple[float, float, float],
    reference_volume: slicer.vtkMRMLScalarVolumeNode,
    segmentation: slicer.vtkMRMLSegmentationNode,
) -> None:
    """Add one segment from a ``(rows, columns)`` mask of a single image, top row first."""
    segment_id = segmentation.GetSegmentation().AddEmptySegment("", name, color)
    slicer.util.updateSegmentBinaryLabelmapFromArray(
        mask[np.newaxis].astype(np.uint8), segmentation, segment_id, reference_volume
    )


def _check_image_size(
    masks: NDArray[np.generic], reference_volume: slicer.vtkMRMLScalarVolumeNode
) -> None:
    shape = slicer.util.arrayFromVolume(reference_volume).shape[:3]
    if masks.ndim != 3 or shape != (1, *masks.shape[1:]):
        raise MedMLXError("The mask dimensions do not match the input image.")


def _add_instance_segments(
    mask_path: Path,
    reference_volume: slicer.vtkMRMLScalarVolumeNode,
    segmentation: slicer.vtkMRMLSegmentationNode,
) -> None:
    """Import an ``(objects, rows, columns)`` stack. Objects can overlap, so each is a segment."""
    stack = cast("NDArray[np.bool_]", np.load(mask_path, allow_pickle=False))
    _check_image_size(stack, reference_volume)
    found = [mask for mask in stack if mask.any()]
    for number, mask in enumerate(found, start=1):
        _add_mask_segment(
            mask, f"object_{number}", color_for_label(number), reference_volume, segmentation
        )


def _add_archive_segments(
    mask_path: Path,
    labels: Mapping[int, LabelInfo],
    reference_volume: slicer.vtkMRMLScalarVolumeNode,
    segmentation: slicer.vtkMRMLSegmentationNode,
) -> Mapping[int, LabelInfo]:
    """Import BioMedParse's ``segmentation.npz`` for a single image. Return its labels.

    A 2D run writes ``masks``: one mask per prompt, in prompt order. They can overlap, so each
    is a segment. An archive can hold one label image, ``segs``, instead.
    """
    texts: list[str] = []
    try:
        with np.load(str(mask_path), allow_pickle=False) as archive:
            merged = "masks" not in archive
            voxels = np.asarray(archive["segs" if merged else "masks"])
            if not merged and len(labels) != len(voxels) and "prompts" in archive:
                texts = [str(text) for text in archive["prompts"]]
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        raise MedMLXError(f"Cannot read the masks in {mask_path.name}: {error}") from error
    if merged and voxels.ndim == 2:
        voxels = voxels[np.newaxis]
    _check_image_size(voxels, reference_volume)
    if texts:
        labels = {
            value: LabelInfo(
                value, text, anatomical_color(text, value), terminology_for_label(text)
            )
            for value, text in enumerate(texts, start=1)
        }
    if merged:
        present = sorted(set(cast("list[int]", voxels.ravel().tolist())))
        found = [(value, voxels[0] == value) for value in present if value]
    else:
        values = list(labels) if len(labels) == len(voxels) else range(1, len(voxels) + 1)
        found = [(value, mask != 0) for value, mask in zip(values, voxels)]
    for value, mask in found:
        info = labels.get(value)
        if not mask.any() or (info is not None and info.name.lower() in _NOT_STRUCTURES):
            continue
        name, color = (
            (info.name, info.color) if info else (f"label_{value}", color_for_label(value))
        )
        _add_mask_segment(mask, name, color, reference_volume, segmentation)
    return labels


def _segment_tag(segment: slicer.vtkSegment, name: str) -> str:
    value = vtk.mutable("")
    return str(value) if segment.GetTag(name, value) else ""


def import_mask(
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
    role: str = "",
) -> slicer.vtkMRMLSegmentationNode:
    """Import a mask as segments, into ``target`` or a new segmentation on the volume's grid.

    ``replace_existing`` removes the target's earlier segments that share a name with a
    structure found in this mask. Labels that the model declares but did not find remove
    nothing. Instances have no names of their own, so they replace the instances that the
    same model imported before. Nothing goes until the import succeeds and finds something.
    """
    if is_npy_instances:
        model_id = model_id or "sam3"  # the only model that writes them
    segmentation = target or _new_segmentation(reference_volume, name)
    earlier = segment_names(segmentation)
    try:
        if is_npy_instances:
            _add_instance_segments(mask_path, reference_volume, segmentation)
        elif is_npz_masks:
            labels = _add_archive_segments(mask_path, labels, reference_volume, segmentation)
        else:
            _add_labelmap_segments(mask_path, labels, reference_volume, segmentation)
    except Exception:
        if target is None:
            slicer.mrmlScene.RemoveNode(segmentation)
        raise
    # Slicer adds a segment only for label values that have voxels.
    added = {
        segment_id: label
        for segment_id, label in segment_names(segmentation).items()
        if segment_id not in earlier
    }
    segments = segmentation.GetSegmentation()
    if replace_existing and added:
        found = set(added.values())
        for segment_id, label in earlier.items():
            if (
                _segment_tag(segments.GetSegment(segment_id), _MODEL_TAG) == model_id
                if is_npy_instances
                else label in found
            ):
                segments.RemoveSegment(segment_id)
    by_name = {info.name: info for info in labels.values()}
    for segment_id, label in added.items():
        segment = segments.GetSegment(segment_id)
        _tag_terminology(segment, by_name.get(label))
        for tag, value in ((_MODEL_TAG, model_id), (_ROLE_TAG, role)):
            if value:
                segment.SetTag(tag, value)
    return segmentation


# ---------------------------------------------------------------------- other files


def import_table(path: Path, name: str) -> slicer.vtkMRMLTableNode:
    """Load a CSV file with text columns, so names, units and blanks stay as written."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.reader(stream))
    if not rows:
        raise MedMLXError(f"{path.name} is empty.")
    table = vtk.vtkTable()
    used: set[str] = set()
    for index, header in enumerate(rows[0]):
        title = header.strip() or f"column_{index + 1}"
        if title in used:  # vtkTable looks columns up by name
            title = f"{title}_{index + 1}"
        used.add(title)
        column = vtk.vtkStringArray()
        column.SetName(title)
        for row in rows[1:]:
            column.InsertNextValue(row[index] if index < len(row) else "")
        table.AddColumn(column)
    node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLTableNode", name)
    node.SetAndObserveTable(table)
    node.SetUseColumnTitleAsColumnHeader(True)
    node.SetLocked(True)
    return node


def import_detections(
    boxes: Sequence[DetectionBox], reference_volume: slicer.vtkMRMLScalarVolumeNode, name: str
) -> slicer.vtkMRMLMarkupsFiducialNode:
    """Add one labeled point and one box per detection, grouped in a folder."""
    hierarchy = slicer.mrmlScene.GetSubjectHierarchyNode()
    folder = hierarchy.CreateFolderItem(hierarchy.GetSceneItemID(), name)
    parent = reference_volume.GetTransformNodeID()
    points = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", name)
    points.CreateDefaultDisplayNodes()
    points.SetAndObserveTransformNodeID(parent)
    hierarchy.SetItemParent(hierarchy.GetItemByDataNode(points), folder)
    for number, box in enumerate(boxes, start=1):
        x, y, z = box.center_ras
        title = f"{box.label} {number} ({box.score:.2f})"
        index = points.AddControlPoint(x, y, z, title)
        sizes = " x ".join(f"{size:.1f}" for size in box.size_mm)
        points.SetNthControlPointDescription(index, f"score {box.score:.3f}, {sizes} mm")
        roi = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsROINode", title)
        roi.CreateDefaultDisplayNodes()
        roi.SetAndObserveTransformNodeID(parent)
        roi.SetCenter(x, y, z)
        roi.SetSize(*box.size_mm)
        roi.SetLocked(True)
        display = roi.GetDisplayNode()
        display.SetHandlesInteractive(False)
        display.SetFillVisibility(False)
        display.SetPointLabelsVisibility(False)
        display.SetPropertiesLabelVisibility(False)
        hierarchy.SetItemParent(hierarchy.GetItemByDataNode(roi), folder)
    points.SetLocked(True)
    return points


def _secondary_segmentation(
    source: slicer.vtkMRMLScalarVolumeNode, model_id: str, role: str
) -> slicer.vtkMRMLSegmentationNode | None:
    """The segmentation that an earlier run of this model wrote for this scan and role."""
    wanted = (source.GetID(), model_id, role)
    return next(
        (
            node
            for node in slicer.util.getNodesByClass("vtkMRMLSegmentationNode")
            if (
                node.GetAttribute(_SOURCE_ATTRIBUTE),
                node.GetAttribute(_MODEL_ATTRIBUTE),
                node.GetAttribute(_ROLE_ATTRIBUTE),
            )
            == wanted
        ),
        None,
    )


def import_all_artifacts(
    artifacts: RunArtifacts,
    reference_volume: slicer.vtkMRMLScalarVolumeNode,
    target_segmentation: slicer.vtkMRMLSegmentationNode | None,
    base_name: str,
    *,
    replace_existing: bool = False,
    references: Mapping[str, slicer.vtkMRMLScalarVolumeNode] | None = None,
    model_id: str = "",
) -> ImportSummary:
    """Import everything a run produced.

    The primary mask goes to ``target_segmentation`` or a new segmentation. Other masks each
    get their own segmentation, which a later run of ``model_id`` on the same scan reuses when
    ``replace_existing`` is set. ``references`` maps a role's prefix to its volume: comparing
    two scans writes ``baseline_mask`` and ``followup_mask`` on different grids.
    """
    summary = ImportSummary(report_text=artifacts.report_text or "")
    masks = sorted(artifacts.masks, key=lambda mask: not mask.is_primary)

    def grid(role: str) -> slicer.vtkMRMLScalarVolumeNode:
        prefix = role.split("_", 1)[0]
        return (references or {}).get(prefix, reference_volume)

    def add(mask: MaskArtifact, target: slicer.vtkMRMLSegmentationNode | None, name: str) -> int:
        """Import one mask and return its segment count, without leaving an empty node."""
        before = set(segment_names(target)) if target else set[str]()
        node = import_mask(
            Path(mask.path),
            mask.labels,
            grid(mask.role),
            target,
            name,
            replace_existing=replace_existing,
            is_npy_instances=mask.is_npy_instances,
            is_npz_masks=mask.is_npz_masks,
            model_id=model_id,
            role=mask.role,
        )
        count = len(set(segment_names(node)) - before)
        if not count and target is None:
            slicer.mrmlScene.RemoveNode(node)
        elif mask.is_primary:
            summary.segmentation = node
        elif count:
            for attribute, value in (
                (_SOURCE_ATTRIBUTE, grid(mask.role).GetID()),
                (_MODEL_ATTRIBUTE, model_id),
                (_ROLE_ATTRIBUTE, mask.role),
            ):
                node.SetAttribute(attribute, value)
            summary.secondary_segmentations.append(node)
        return count

    for mask in masks:
        if mask.is_primary:
            summary.segments += add(mask, target_segmentation, base_name)
        else:
            earlier = (
                _secondary_segmentation(grid(mask.role), model_id, mask.role)
                if replace_existing and model_id
                else None
            )
            add(mask, earlier, f"{base_name} {mask.name}")
    for volume in artifacts.volumes:
        node = slicer.util.loadVolume(
            str(volume.path), {"name": f"{base_name} {volume.name}", "show": False}
        )
        node.SetAndObserveTransformNodeID(grid(volume.role).GetTransformNodeID())
        summary.volumes.append(node)
    for transform in artifacts.transforms:
        node = slicer.util.loadTransform(str(transform.path))
        node.SetName(slicer.mrmlScene.GenerateUniqueName(f"{base_name} {transform.name}"))
        node.SetAndObserveTransformNodeID(grid(transform.role).GetTransformNodeID())
        summary.transforms.append(node)
    for table in artifacts.tables:
        summary.tables.append(import_table(Path(table.path), f"{base_name} {table.name}"))
    if artifacts.detections_path is not None:
        boxes = parse_detections_file(Path(artifacts.detections_path))
        summary.detections = len(boxes)
        if boxes:
            import_detections(boxes, reference_volume, f"{base_name} detections")
    return summary
