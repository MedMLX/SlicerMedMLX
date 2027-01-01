"""Display colors and segment property codes shared by all Slicer models."""

from __future__ import annotations

import pytest

from MedMLXLib.colors import (
    TerminologyInfo,
    anatomical_color,
    fallback_color,
    terminology_for_label,
)


def test_palette_normalization_priority_and_fallback() -> None:
    assert anatomical_color("Liver", 12) == (0.5725, 0.2431, 0.1804)
    assert anatomical_color("Liver Tumor", 12) == (0.251, 0.8784, 0.3765)
    assert anatomical_color("Pulmonary Vein", 1) == anatomical_color("pulmonary_vein", 2)
    assert anatomical_color("hepatic-vessel", 3) == (0.2196, 0.7686, 0.9098)
    assert anatomical_color("unknown", 3) == fallback_color(3) == (0.8, 0.2, 0.7252)


def test_hip_is_a_bone_only_as_a_whole_word() -> None:
    assert anatomical_color("hip_left", 1) == anatomical_color("femur", 2)
    for name in ("Left-Hippocampus", "ctx-rh-parahippocampal"):
        assert anatomical_color(name, 1) == anatomical_color("brain", 2)
    assert anatomical_color("ship", 1) == fallback_color(1)


def test_synthseg_ventricles_are_distinct_from_cardiac_chambers() -> None:
    csf = anatomical_color("CSF", 1)
    heart = anatomical_color("heart", 2)
    assert csf != heart
    for name in (
        "Left-Lateral-Ventricle",
        "Left-Inf-Lat-Vent",
        "3rd-Ventricle",
        "4th-Ventricle",
        "Right-Lateral-Ventricle",
        "Right-Inf-Lat-Vent",
        "cerebral_ventricle",
        "brain ventricle",
    ):
        assert anatomical_color(name, 3) == csf, name
    for name in (
        "heart_ventricle_left",
        "heart_ventricle_right",
        "heart_myocardium",
        "heart_atrium_left",
        "heart_atrium_right",
    ):
        assert anatomical_color(name, 3) == heart, name


def test_pathology_precedes_anatomy_and_preserves_laterality() -> None:
    assert terminology_for_label("Left kidney cyst") == TerminologyInfo(
        "49755003", "Morphologically Abnormal Structure", "367643001", "Cyst", "7771000", "Left"
    )
    assert terminology_for_label("kidney_right") == TerminologyInfo(
        "91772007", "Organ", "64033007", "Kidney", "24028007", "Right"
    )
    assert terminology_for_label("unspecified object") is None


@pytest.mark.parametrize(
    ("name", "code", "side"),
    [
        ("bilateral pleural effusion", "60046008", "51440002"),
        ("left lateral ventricle", "66720007", "7771000"),
        ("right ventricle", "53085002", None),
        ("left_right_kidneys", "64033007", None),
        ("portal vein", "32764006", None),
        ("T12", "51282000", None),
        ("spinal cord", "2748008", None),
        ("left pulmonary artery", "81040000", "7771000"),
        ("hepatic lesion", "52988006", None),
    ],
)
def test_specific_anatomy_and_modifiers(name: str, code: str, side: str | None) -> None:
    info = terminology_for_label(name)
    assert info is not None
    assert (info.scheme, info.type_code, info.laterality_code) == ("SCT", code, side)
