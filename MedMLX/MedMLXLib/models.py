"""Model discovery filters, Slicer controls and their MedMLX runner arguments."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from MedMLXLib.client import ModelInfo

SUPPORTED_TASKS: tuple[str, ...] = ("segmentation", "correspondence", "detection", "workflow")
SUPPORTED_WORKFLOW_IDS: frozenset[str] = frozenset({"measure", "compare-scans"})
TASK_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("all", "All tasks"),
    ("segmentation", "Segmentation"),
    ("interactive", "Interactive"),
    ("correspondence", "Registration"),
    ("detection", "Detection"),
    ("workflow", "Volumetry & Compare"),
)
MODALITY_FILTERS: tuple[tuple[str, str], ...] = (
    ("all", "All modalities"),
    ("CT", "CT"),
    ("MRI", "MRI"),
    ("PET", "PET"),
    ("2D", "2D / Photo"),
)


@dataclass(frozen=True)
class ControlField:
    name: str
    label: str
    kind: str
    default: object = None
    choices: tuple[str, ...] = ()
    placeholder: str = ""
    tooltip: str = ""
    omit_when_2d: bool = False
    depends_on: tuple[str, object] | None = None


@dataclass(frozen=True)
class ModelGuide:
    arguments: dict[str, object] = field(default_factory=lambda: {})
    fact: str = ""
    note: str = ""
    placeholder: str = "Optional JSON"
    tooltip: str = "Extra model arguments as JSON, listed in the model's documentation"
    controls: tuple[ControlField, ...] = ()
    interactive_kind: str = ""
    supports_2d: bool = False
    requires_2d: bool = False
    export_2d_format: str = "png"
    supports_multichannel_local: bool = False


def _choice(name: str, label: str, *choices: str) -> ControlField:
    return ControlField(name, label, "choice", choices[0], choices)


def _flag(name: str, label: str, default: bool = False) -> ControlField:
    return ControlField(name, label, "bool", default)


def _precision(*tiers: str) -> ControlField:
    return _choice("precision", "Precision", *tiers)


_MODE = _choice("mode", "Mode", "fast", "standard", "coarse")
_CLASSES = ControlField("classes", "Classes", "list", placeholder="Comma-separated names")
_CT = _precision("fast-fp32", "fast-fp16", "source-fp32")
_MR = _precision("source-fp32", "fast-fp32", "fast-fp16")
_SOURCE = _precision("source-fp32", "fast-fp16")
_BF16 = _precision("source-fp32", "tf32", "fast-bf16")
_CHECKPOINT = "MedSAM2_CTLesion.safetensors"
_PRESETS = ("liver", "spleen", "kidneys", "prostate", "hemorrhage", "effusion")


def _total(*, mr: bool, body: bool) -> ModelGuide:
    controls: list[ControlField] = []
    if body:
        controls.append(_choice("mode", "Mode", "fast", "standard"))
    else:
        controls.extend((_MODE, ControlField("roi_subset", "ROI subset", "list"), _CLASSES))
        if not mr:
            controls.append(_flag("body_seg", "Crop to body"))
    controls.append(_MR if mr or body else _CT)
    return ModelGuide(
        arguments={"mode": "fast"},
        controls=tuple(controls),
        note="Fast mode uses a coarser grid. Choose standard for finer detail.",
    )


_VISTA = ModelGuide(
    interactive_kind="vista3d",
    controls=(_CLASSES, _MR),
    note="Select classes for automatic segmentation or place points for one object.",
)
_REGISTRATION = (
    _choice("moving_modality", "Moving modality", "ct", "mri"),
    _choice("fixed_modality", "Fixed modality", "ct", "mri"),
    _SOURCE,
)
_GUIDES = {
    "totalsegmentator": _total(mr=False, body=False),
    "totalsegmentator-mr": _total(mr=True, body=False),
    "totalsegmentator-body": _total(mr=False, body=True),
    "totalsegmentator-body-mr": _total(mr=True, body=True),
    "nninteractive": ModelGuide(
        interactive_kind="nninteractive",
        note="Use positive and negative prompts to refine one object.",
        controls=(_flag("do_autozoom", "Auto zoom", True), _precision("fast-fp16", "source-fp32")),
    ),
    "medsam2": ModelGuide(
        interactive_kind="medsam2",
        supports_2d=True,
        export_2d_format="jpeg_dir",
        fact="CT lesions",
        note="Place a box, add points or supply a prompt mask.",
        controls=(
            _choice("propagation", "Propagation", "none", "both", "forward", "reverse"),
            ControlField(
                "hu_window",
                "HU window",
                "text",
                placeholder="-160, 240",
                tooltip="Optional CT window [low, high]",
                omit_when_2d=True,
            ),
            ControlField("checkpoint_name", "Checkpoint", "text", _CHECKPOINT),
            _BF16,
        ),
    ),
    "mlx-segment-ct": _VISTA,
    "mlx-segment-ctmr": _VISTA,
    "sam3": ModelGuide(
        interactive_kind="sam3",
        supports_2d=True,
        requires_2d=True,
        note="Use a single image with text, points or a box.",
        controls=(
            ControlField("prompt", "Prompt", "text", placeholder="e.g. surgical instrument"),
            _choice("mode", "Mode", "grounding", "interactive"),
            ControlField("confidence_threshold", "Confidence threshold", "float", 0.5),
            _precision("fp32", "tf32"),
        ),
    ),
    "biomedparse": ModelGuide(
        supports_2d=True,
        note="Select the scan type and CT site for volume inputs.",
        controls=(
            ControlField(
                "modality", "Modality", "choice", "ct", ("ct", "other"), omit_when_2d=True
            ),
            ControlField(
                "ct_site",
                "CT site",
                "choice",
                "abdomen",
                ("abdomen", "lung", "pelvis", "liver", "colon", "pancreas"),
                omit_when_2d=True,
                depends_on=("modality", "ct"),
            ),
            ControlField(
                "instance_segmentation", "Separate instances", "bool", False, omit_when_2d=True
            ),
            _BF16,
        ),
    ),
    "flexray": ModelGuide(
        supports_2d=True,
        requires_2d=True,
        fact="Chest radiographs",
        controls=(
            ControlField(
                "label_name",
                "Structure",
                "editable_choice",
                "lungs",
                (
                    "lungs",
                    "heart",
                    "clavicles",
                    "ribs",
                    "spine",
                    "diaphragm",
                    "aorta",
                    "trachea",
                    "mediastinum",
                    "scapulae",
                    "rib_1",
                    "rib_5",
                    "vertebra_t1",
                    "vertebra_l1",
                ),
                tooltip="Any of FleXray's 61 structure names",
            ),
            _flag("ensemble", "Ensemble"),
            ControlField("threshold", "Threshold", "float", 0.5),
        ),
    ),
    "flexible-unet": ModelGuide(supports_2d=True, requires_2d=True),
    "synthseg": ModelGuide(
        controls=(
            _flag("robust", "Robust"),
            _flag("fast", "Fast"),
            _flag("parc", "Parcellation", True),
            _flag("save_posteriors", "Save posteriors"),
            _SOURCE,
        )
    ),
    "siam-v4": ModelGuide(
        controls=(
            _flag("lowres", "Low resolution"),
            ControlField("regions", "Regions", "editable_choice", "none", ("none", "all")),
            _flag("regroup_regions", "Regroup regions"),
            _precision("fast-fp32", "fast-fp16"),
        )
    ),
    "mrsegmentator": ModelGuide(
        note="Select the local MRSegmentator weights folder.",
        controls=(
            ControlField(
                "weights_path", "Weights", "dir", "~/.cache/medmlx/mrsegmentator/1.2-base"
            ),
            _flag("fast", "Fast"),
        ),
    ),
    "nnunet": ModelGuide(supports_multichannel_local=True, controls=(_CT,)),
    "unigradicon": ModelGuide(
        controls=_REGISTRATION,
        note="Use the same modality for both scans.",
    ),
    "multigradicon": ModelGuide(controls=_REGISTRATION),
    "lung-nodule": ModelGuide(
        controls=(
            _flag("resample_raw_input", "Resample raw input", True),
            _precision("source-fp32", "fast-fp32"),
        )
    ),
    "measure": ModelGuide(
        note="Choose a preset for a scan or clear the preset to measure an existing mask.",
        controls=(
            ControlField("preset", "Preset", "choice", "liver", ("", *_PRESETS)),
            _MODE,
            ControlField("psa", "PSA", "optional_float", depends_on=("preset", "prostate")),
            ControlField(
                "height_cm", "Height (cm)", "optional_float", depends_on=("preset", "kidneys")
            ),
            _flag("per_component", "Measure each component"),
        ),
    ),
    "compare-scans": ModelGuide(
        controls=(
            _choice("preset", "Preset", *_PRESETS, ""),
            _MODE,
            ControlField("lesions", "Lesions", "list", placeholder="e.g. cancer"),
            _choice("modality", "Modality", "", "ct", "mri"),
        )
    ),
}


def guide_for(model_id: str) -> ModelGuide:
    key = "biomedparse" if model_id.startswith("biomedparse") else model_id
    return _GUIDES.get(key, ModelGuide())


def is_supported_slicer_model(model: ModelInfo) -> bool:
    return model.task in SUPPORTED_TASKS and (
        model.task != "workflow" or model.id in SUPPORTED_WORKFLOW_IDS
    )


def model_category(model: ModelInfo) -> str:
    return "interactive" if guide_for(model.id).interactive_kind else model.task


def infer_model_modalities(model: ModelInfo) -> frozenset[str]:
    """Infer filter tags from catalog text and known inputs, without importing providers."""
    guide = guide_for(model.id)
    if guide.requires_2d:
        return frozenset({"2D"})
    words = set(re.findall("[a-z0-9]+", f"{model.id} {model.label} {model.summary}".lower()))
    tags: set[str] = set()
    if guide.supports_2d or words & {"2d", "photo", "radiograph", "xray"}:
        tags.add("2D")
    if words & {"ct", "cta", "ctmr", "petct"} or model.id in {
        "totalsegmentator",
        "totalsegmentator-body",
        "lung-nodule",
        "medsam2",
    }:
        tags.add("CT")
    if words & {"mr", "mri", "ctmr", "mrsegmentator", "flair", "t1w", "t2w"}:
        tags.add("MRI")
    if words & {"pet", "autopet", "petct", "fdg"}:
        tags.add("PET")
    if model.id in {
        "unigradicon",
        "multigradicon",
        "synthseg",
        "siam-v4",
        "nninteractive",
        "measure",
        "compare-scans",
    } or model.id.startswith("biomedparse"):
        tags.update(("CT", "MRI"))
    return frozenset(tags)


def filter_models(
    models: Sequence[ModelInfo],
    *,
    query: str = "",
    category: str = "all",
    modality: str = "all",
    include_all: bool = False,
) -> list[ModelInfo]:
    """Keep installed, supported models, showing superseded and animal models on request."""
    terms = query.casefold().split()
    matches: list[ModelInfo] = []
    for model in models:
        if not is_supported_slicer_model(model):
            continue
        if not include_all and (model.superseded_by or model.species != "human"):
            continue
        if category != "all" and category != model_category(model):
            continue
        if modality != "all" and modality.upper() not in infer_model_modalities(model):
            continue
        text = f"{model.id} {model.label} {model.summary}".casefold()
        if all(term in text for term in terms):
            matches.append(model)
    return sorted(
        matches,
        key=lambda m: (
            bool(m.superseded_by or m.species != "human"),
            m.id != "totalsegmentator",
            m.label.casefold(),
        ),
    )


def _finite(text: str, label: str) -> float:
    try:
        value = float(text)
    except ValueError as error:
        raise ValueError(f"{label} must be a number.") from error
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite.")
    return value


def _window(text: str) -> list[float]:
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    parts = text.split(",")
    if len(parts) != 2:
        raise ValueError("HU window must contain two numbers [low, high].")
    low, high = (_finite(part, "HU window") for part in parts)
    if low >= high:
        raise ValueError("HU window low must be less than high.")
    return [low, high]


def serialize_control_values(
    guide: ModelGuide,
    values: Mapping[str, object],
    *,
    is_2d: bool = False,
) -> dict[str, object]:
    """Serialize supplied controls only. Hidden or blank optional inputs stay unset."""
    result: dict[str, object] = {}
    defaults = {control.name: control.default for control in guide.controls}
    for control in guide.controls:
        name = control.name
        raw = values.get(name)
        if raw is None or (is_2d and control.omit_when_2d):
            continue
        if control.depends_on:
            key, expected = control.depends_on
            if values.get(key, defaults.get(key)) != expected:
                continue
        text = str(raw).strip()
        if not text or (name == "checkpoint_name" and text == _CHECKPOINT):
            continue
        if control.kind == "list":
            items = [part.strip() for part in text.split(",") if part.strip()]
            if items:
                result[name] = items
        elif control.kind in ("float", "optional_float"):
            result[name] = _finite(text, control.label)
        elif control.kind == "bool":
            if text.lower() not in ("true", "false", "1", "0"):
                raise ValueError(f"{control.label} must be true or false.")
            result[name] = text.lower() in ("true", "1")
        elif control.kind == "dir":
            result[name] = os.path.expanduser(text)
        elif name == "hu_window":
            result[name] = _window(text)
        else:
            result[name] = text
    # Only workflows using a TotalSegmentator preset accept a resolution tier.
    if "preset" in defaults and result.get("preset") not in ("liver", "spleen", "kidneys"):
        result.pop("mode", None)
    if "lesions" in defaults and not result.get("lesions"):
        result.pop("modality", None)
    if result.get("regroup_regions") and str(result.get("regions", "none")).casefold() in (
        "none",
        "all",
    ):
        raise ValueError(
            "Regroup regions requires naming specific sub-regions (not 'none' or 'all')."
        )
    return result


def pet_suv_warning(model_id: str, slot_key: str, max_value: float) -> str | None:
    """Mirror medmlx.pet.require_plausible_suv for PET inputs exported as NIfTI."""
    if slot_key.split(".")[-1] in {"pet", "pet_path"} and max_value > 1000:
        return (
            f"{model_id} expects PET in SUV. The maximum ({max_value:g}) suggests "
            "unscaled activity. Check the PET units before running."
        )
    return None
