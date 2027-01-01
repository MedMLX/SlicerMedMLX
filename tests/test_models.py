"""Catalog filtering and conversion of model-specific form inputs."""

from __future__ import annotations

from pathlib import Path

import pytest

from MedMLXLib.client import ModelInfo
from MedMLXLib.models import (
    filter_models,
    guide_for,
    infer_model_modalities,
    is_supported_slicer_model,
    model_category,
    pet_suv_warning,
    serialize_control_values,
)


def test_discovery_keeps_supported_tasks_and_hides_legacy_and_animal_models() -> None:
    total = ModelInfo("totalsegmentator", "TotalSegmentator", "segmentation", "")
    old = ModelInfo("old", "Old", "segmentation", "", superseded_by=total.id)
    mouse = ModelInfo("small", "Small", "segmentation", "", species="mouse")
    workflow = ModelInfo("measure", "Measure", "workflow", "")
    other = ModelInfo("segment-radiomics", "Radiomics", "workflow", "")
    registration = ModelInfo("multigradicon", "Register", "correspondence", "")
    detection = ModelInfo("lung-nodule", "Lung", "detection", "Chest CT")
    sam = ModelInfo("sam3", "SAM 3", "segmentation", "Text prompt")
    models = [old, mouse, workflow, other, registration, detection, sam, total]
    assert not is_supported_slicer_model(other)
    assert filter_models(models) == [total, detection, workflow, registration, sam]
    assert filter_models(models, include_all=True)[-2:] == [old, mouse]
    assert model_category(sam) == "interactive"
    assert filter_models(models, category="interactive", modality="2D") == [sam]
    assert filter_models(models, category="correspondence", modality="MRI") == [registration]
    assert filter_models(models, query="chest NODULE") == [detection]
    assert filter_models(models, category="workflow") == [workflow]


def test_modalities_use_tokens_and_guide() -> None:
    assert infer_model_modalities(ModelInfo("autopet", "FDG", "segmentation", "CT")) == {
        "PET",
        "CT",
    }
    assert infer_model_modalities(ModelInfo("mlx-segment-ctmr", "", "segmentation", "")) == {
        "CT",
        "MRI",
    }
    assert infer_model_modalities(ModelInfo("object", "Detection", "detection", "")) == set()
    assert infer_model_modalities(ModelInfo("flexray", "", "segmentation", "")) == {"2D"}


def test_controls_for_volume_and_single_frame_inputs() -> None:
    guide = guide_for("biomedparse-v2")
    values = {"modality": "ct", "ct_site": "lung", "instance_segmentation": False}
    assert guide.supports_2d and not guide.requires_2d
    assert serialize_control_values(guide, values) == values
    assert serialize_control_values(guide, values, is_2d=True) == {}
    assert serialize_control_values(guide, {**values, "modality": "other"}) == {
        "modality": "other",
        "instance_segmentation": False,
    }
    assert guide_for("medsam2").export_2d_format == "jpeg_dir"
    assert serialize_control_values(
        guide_for("medsam2"), {"hu_window": "-100,200", "propagation": "none"}, is_2d=True
    ) == {"propagation": "none"}
    assert guide_for("nnunet").supports_multichannel_local


@pytest.mark.parametrize("window", ["-160, 240", "[-160, 240]"])
def test_medsam_window_and_checkpoint(window: str) -> None:
    assert serialize_control_values(
        guide_for("medsam2"),
        {
            "hu_window": window,
            "checkpoint_name": "MedSAM2_CTLesion.safetensors",
        },
    ) == {"hu_window": [-160.0, 240.0]}


@pytest.mark.parametrize("window", ["1", "1,2,3", "[1,2", "nan,2", "0,inf", "bad,2", "2,1"])
def test_malformed_window(window: str) -> None:
    with pytest.raises(ValueError, match="HU window"):
        serialize_control_values(guide_for("medsam2"), {"hu_window": window})


def test_controls_apply_dependencies_and_omit_blank_optional_fields() -> None:
    guide = guide_for("measure")
    values = {"preset": "kidneys", "height_cm": "172", "psa": "unused"}
    assert serialize_control_values(guide, values) == {"preset": "kidneys", "height_cm": 172.0}
    assert serialize_control_values(guide, {"preset": "prostate", "psa": ""}) == {
        "preset": "prostate"
    }
    assert serialize_control_values(
        guide_for("compare-scans"),
        {
            "lesions": " cancer, , cyst,",
            "modality": "",
            "preset": "",
        },
    ) == {"lesions": ["cancer", "cyst"]}
    assert serialize_control_values(
        guide_for("flexray"),
        {
            "threshold": "0.7",
            "label_name": "rib_6",
            "ensemble": "false",
        },
    ) == {"threshold": 0.7, "label_name": "rib_6", "ensemble": False}
    assert serialize_control_values(guide_for("mrsegmentator"), {"weights_path": "~/model"}) == {
        "weights_path": str(Path.home() / "model")
    }


@pytest.mark.parametrize("suffix", ["", "-mr", "-body", "-body-mr"])
def test_total_defaults_and_empty_lists(suffix: str) -> None:
    guide = guide_for("totalsegmentator" + suffix)
    assert guide.arguments == {"mode": "fast"}
    assert guide.controls[0].default == "fast"
    assert serialize_control_values(guide, {"roi_subset": "  ,", "classes": ""}) == {}


def test_pet_sanity_check_does_not_flag_the_paired_ct() -> None:
    assert "SUV" in (pet_suv_warning("autopet", "image_paths.pet", 8500) or "")
    assert pet_suv_warning("autopet", "image_paths.ct", 8500) is None
    assert pet_suv_warning("autopet", "image_paths.pet", 32) is None


@pytest.mark.parametrize("workflow", ["measure", "compare-scans"])
def test_workflow_mode_only_for_runners_with_resolution_tiers(workflow: str) -> None:
    guide = guide_for(workflow)
    for cleared in ("", None, "  "):
        assert serialize_control_values(guide, {"preset": cleared, "mode": "fast"}) == {}
    for preset in ("prostate", "hemorrhage", "effusion"):
        assert serialize_control_values(guide, {"preset": preset, "mode": "fast"}) == {
            "preset": preset
        }
    values = {"preset": "liver", "mode": "fast"}
    assert serialize_control_values(guide, values) == values


def test_compare_modality_requires_nonempty_lesions() -> None:
    guide = guide_for("compare-scans")
    for lesions in (None, "", " ,  , "):
        assert serialize_control_values(guide, {"lesions": lesions, "modality": "ct"}) == {}
