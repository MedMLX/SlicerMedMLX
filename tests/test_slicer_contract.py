"""Contracts between the MedMLX 0.18 catalog, Slicer controls and output import."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol, TypedDict, cast

import pytest

from MedMLXLib import client, install, models, server
from MedMLXLib.colors import anatomical_color

# Abbreviated list_models rows. Keep expected facets separate from the descriptive
# text: some providers only disclose their modality in the summary or model ID.
# (id, display label, summary, expected Slicer category, expected filter matches)
_CATALOG = (
    ("totalsegmentator", "TotalSegmentator", "117 organs", "segmentation", "CT"),
    ("totalsegmentator-mr", "TotalSegmentator MRI", "", "segmentation", "MRI"),
    ("totalsegmentator-body", "Body CT", "", "segmentation", "CT"),
    ("totalsegmentator-body-mr", "Body MRI", "", "segmentation", "MRI"),
    ("biomedparse-v2", "BioMedParse v2", "Text-guided", "segmentation", "CT MRI 2D"),
    ("flexray", "FleXray", "Anatomy on a radiograph", "segmentation", "2D"),
    ("flexible-unet", "FlexibleUNet", "Endoscopic tools", "segmentation", "2D"),
    ("synthseg", "SynthSeg 2.0", "Brain MRI or CT", "segmentation", "CT MRI"),
    ("siam", "SIAM", "Head tissue on MRI or CT", "segmentation", "CT MRI"),
    ("siam-v4", "SIAM v4", "Head tissue on MRI or CT", "segmentation", "CT MRI"),
    ("mrsegmentator", "MRSegmentator", "", "segmentation", "MRI"),
    ("nnunet", "nnU-Net", "Local model folder", "segmentation", ""),
    ("nnunet-autopet", "AutoPET II", "CT and SUV PET", "segmentation", "CT PET"),
    ("nnunet-autopet2023", "AutoPET II 2023 PET/CT", "", "segmentation", "CT PET"),
    ("nnunet-mouse-tumor-ct", "MouseTumorCT", "micro-CT", "segmentation", "CT"),
    ("nnunet-imagecas", "ImageCAS", "Coronary CTA", "segmentation", "CT"),
    ("nnunet-brats2021", "BraTS 2021", "Brain MRI", "segmentation", "MRI"),
    ("medsam2", "MedSAM2", "NIfTI or JPEG frames", "interactive", "CT 2D"),
    ("nninteractive", "nnInteractive", "CT, MRI and PET", "interactive", "CT MRI PET"),
    ("mlx-segment-ct", "NV-Segment-CT", "VISTA-3D", "interactive", "CT"),
    ("mlx-segment-ctmr", "NV-Segment-CTMR", "", "interactive", "CT MRI"),
    ("sam3", "SAM 3", "Image segmentation", "interactive", "2D"),
    ("unigradicon", "uniGradICON", "3D registration", "correspondence", "CT MRI"),
    ("multigradicon", "multiGradICON", "3D registration", "correspondence", "CT MRI"),
    ("lung-nodule", "Lung nodule CT detection", "Boxes and scores", "detection", "CT"),
    ("measure", "3D organ and lesion volumetry", "", "workflow", "CT MRI"),
    ("compare-scans", "Volume change between two scans", "", "workflow", "CT MRI"),
)
_EXCLUDED = {
    "mlxradiomics": "feature-extraction",
    "segment-radiomics": "workflow",
    "reason-ct-tools": "workflow",
    "fdg-pet-ct": "generation",
    "medgemma": "report-generation",
    "merlin": "feature-extraction",
}
_HIDDEN = {"siam", "nnunet-mouse-tumor-ct"}


@pytest.fixture(scope="module")
def catalog() -> list[client.ModelInfo]:
    rows: list[dict[str, object]] = [
        {
            "id": key,
            "label": label,
            "summary": summary,
            "task": "segmentation" if category == "interactive" else category,
            "species": "mouse" if key == "nnunet-mouse-tumor-ct" else "human",
            "superseded_by": "siam-v4" if key == "siam" else None,
        }
        for key, label, summary, category, _ in _CATALOG
    ]
    rows.extend({"id": key, "task": task} for key, task in _EXCLUDED.items())

    return _read_catalog(rows)


def _read_catalog(rows: Sequence[Mapping[str, object]]) -> list[client.ModelInfo]:
    class CatalogClient(client.McpHttpClient):
        def call_tool(
            self,
            name: str,
            arguments: Mapping[str, object],
            *,
            timeout: float = 30.0,
            on_progress: client.Status | None = None,
        ) -> dict[str, object]:
            assert name == "list_models" and "task" not in arguments
            assert arguments["verbose"] is True
            return {"models": rows, "total_count": len(rows), "has_more": False}

    return CatalogClient().list_models(task=None)


class _CatalogRow(TypedDict):
    id: str
    task: str
    species: str


class _Listing(TypedDict):
    models: list[_CatalogRow]


class _Parameter(TypedDict):
    name: str


class _Description(TypedDict):
    parameters: list[_Parameter]


class _RunCheck(TypedDict):
    arguments_valid: bool
    reason: str | None


class _InstalledAPI(Protocol):
    def list_models(self) -> _Listing: ...
    def describe_model(self, model_id: str) -> _Description: ...
    def check_run_arguments(self, model_id: str, arguments: Mapping[str, object]) -> _RunCheck: ...


def _check_guided_runs(api: _InstalledAPI, installed: set[str], frames: Path) -> None:
    """Check binding independently of scan paths, local weights and Metal readiness."""
    scan = "scan.nii.gz"
    pair = {"baseline_path": scan, "followup_path": "followup.nii.gz"}
    box = client.medsam2_prompt_args(box_xyxy=(5, 5, 15, 15))
    cases: list[tuple[str, bool, Mapping[str, object], Mapping[str, object]]] = [
        (
            "biomedparse-v2",
            True,
            {"image_path": "scan.png", "prompt": "liver"},
            {"instance_segmentation": True},
        ),
        (
            "biomedparse-v2",
            False,
            {"image_path": scan, "prompt": "liver"},
            {"instance_segmentation": True},
        ),
        ("medsam2", True, {"image_path": str(frames), **box}, {"hu_window": "-160,240"}),
        ("medsam2", False, {"image_path": scan, **box}, {"hu_window": "-160,240"}),
        ("measure", False, {"mask_path": "mask.nii.gz"}, {"preset": ""}),
        ("measure", False, {"image_path": scan}, {"preset": "kidneys", "height_cm": "172"}),
        ("compare-scans", False, pair, {"lesions": "cancer", "modality": "ct"}),
        ("compare-scans", False, pair, {"lesions": "", "modality": "ct"}),
        ("compare-scans", False, {**pair, "model_id": "nnunet-liver"}, {"preset": ""}),
        (
            "siam-v4",
            False,
            {"image_path": scan},
            {"regions": "GM_AssN,WM", "regroup_regions": True},
        ),
    ]
    for key, is_2d, inputs, overrides in cases:
        if key not in installed:
            continue
        guide = models.guide_for(key)
        values = {field.name: field.default for field in guide.controls}
        controls = models.serialize_control_values(guide, {**values, **overrides}, is_2d=is_2d)
        arguments = {**guide.arguments, **controls, **inputs, "output_dir": "out"}
        check = api.check_run_arguments(key, arguments)
        assert check["arguments_valid"], (key, arguments, check["reason"])


def test_installed_catalog_and_runner_signatures(tmp_path: Path) -> None:
    """Also exercise every installed provider when run under the MedMLX interpreter."""
    api = cast(_InstalledAPI, pytest.importorskip("medmlx.api"))
    rows = api.list_models()["models"]

    catalog = _read_catalog(rows)
    supported = models.filter_models(catalog, include_all=True)
    expected = {
        row["id"]
        for row in rows
        if row["task"] in {"segmentation", "detection", "correspondence"}
        or row["id"] in {"measure", "compare-scans"}
    }
    assert expected and {model.id for model in supported} == expected
    _check_guided_runs(api, expected, tmp_path)
    # An installation may include only a subset of providers.
    assert {row["id"] for row in rows} == {model.id for model in catalog}
    assert {model.id for model in models.filter_models(catalog)} == {
        row["id"]
        for row in rows
        if row["id"] in expected and row["species"] == "human" and not row.get("superseded_by")
    }
    for model in supported:
        payload = api.describe_model(model.id)
        details = client.parse_model_details(payload)
        assert details.options, model.id
        declared = {param["name"] for param in payload["parameters"]}
        controls = {field.name for field in models.guide_for(model.id).controls}
        assert controls <= declared, model.id
        for option in details.options:
            images = {slot.key.split(".")[0] for slot in option.images}
            assert images and images | set(option.arguments) <= declared, model.id


def test_catalog_facets(catalog: list[client.ModelInfo]) -> None:
    by_id = {row.id: row for row in catalog}
    categories = {category for _, _, _, category, _ in _CATALOG}
    modalities = {tag for _, _, _, _, tags in _CATALOG for tag in tags.split()}
    assert {key for key, _ in models.TASK_CATEGORIES} == categories | {"all"}
    assert {key for key, _ in models.MODALITY_FILTERS} == modalities | {"all"}
    for key, _, _, category, tags in _CATALOG:
        model = by_id[key]
        assert models.is_supported_slicer_model(model)
        assert models.model_category(model) == category, key
        assert models.infer_model_modalities(model) == set(tags.split()), key
    for key in _EXCLUDED:
        assert not models.is_supported_slicer_model(by_id[key])


@pytest.mark.parametrize("category", [key for key, _ in models.TASK_CATEGORIES])
@pytest.mark.parametrize("modality", [key for key, _ in models.MODALITY_FILTERS])
@pytest.mark.parametrize("include_all", [False, True])
def test_catalog_filters(
    catalog: list[client.ModelInfo], category: str, modality: str, include_all: bool
) -> None:
    expected = {
        key
        for key, _, _, task, tags in _CATALOG
        if category in ("all", task)
        and (modality == "all" or modality in tags.split())
        and (include_all or key not in _HIDDEN)
    }
    shown = models.filter_models(
        catalog, category=category, modality=modality, include_all=include_all
    )
    assert {row.id for row in shown} == expected
    if "totalsegmentator" in expected:
        assert shown[0].id == "totalsegmentator"


@pytest.mark.parametrize(
    ("key", "values", "expected"),
    [
        (
            "totalsegmentator",
            {"mode": "fast", "classes": "liver, aorta", "body_seg": True},
            {"mode": "fast", "classes": ["liver", "aorta"], "body_seg": True},
        ),
        (
            "totalsegmentator-mr",
            {"roi_subset": "liver, spleen", "mode": "standard"},
            {"roi_subset": ["liver", "spleen"], "mode": "standard"},
        ),
        ("totalsegmentator-body", {"mode": "fast"}, {"mode": "fast"}),
        ("totalsegmentator-body-mr", {"mode": "standard"}, {"mode": "standard"}),
        (
            "biomedparse-v2",
            {"modality": "ct", "ct_site": "lung"},
            {"modality": "ct", "ct_site": "lung"},
        ),
        ("biomedparse-v2", {"modality": "other", "ct_site": "lung"}, {"modality": "other"}),
        (
            "flexray",
            {"label_name": "rib_5", "threshold": "0.6", "ensemble": True},
            {"label_name": "rib_5", "threshold": 0.6, "ensemble": True},
        ),
        (
            "synthseg",
            {"robust": True, "parc": False, "save_posteriors": True},
            {"robust": True, "parc": False, "save_posteriors": True},
        ),
        (
            "medsam2",
            {"hu_window": "[-160, 240]", "propagation": "both"},
            {"hu_window": [-160, 240], "propagation": "both"},
        ),
        ("medsam2", {"hu_window": "-100.5, 200"}, {"hu_window": [-100.5, 200]}),
        ("nninteractive", {"do_autozoom": "false"}, {"do_autozoom": False}),
        ("mlx-segment-ct", {"classes": " liver, spleen, "}, {"classes": ["liver", "spleen"]}),
        ("mlx-segment-ctmr", {"classes": "liver"}, {"classes": ["liver"]}),
        (
            "sam3",
            {"prompt": " lesion ", "mode": "grounding", "confidence_threshold": "0.25"},
            {"prompt": "lesion", "mode": "grounding", "confidence_threshold": 0.25},
        ),
        (
            "siam-v4",
            {"regions": "GM_AssN,WM", "regroup_regions": True, "lowres": False},
            {"regions": "GM_AssN,WM", "regroup_regions": True, "lowres": False},
        ),
        (
            "mrsegmentator",
            {"weights_path": "~/weights", "fast": True},
            {"weights_path": str(Path.home() / "weights"), "fast": True},
        ),
        ("nnunet", {"precision": "fast-fp16"}, {"precision": "fast-fp16"}),
        (
            "unigradicon",
            {"moving_modality": "mri", "fixed_modality": "mri"},
            {"moving_modality": "mri", "fixed_modality": "mri"},
        ),
        (
            "multigradicon",
            {"moving_modality": "ct", "fixed_modality": "mri"},
            {"moving_modality": "ct", "fixed_modality": "mri"},
        ),
        ("lung-nodule", {"resample_raw_input": "1"}, {"resample_raw_input": True}),
        (
            "measure",
            {"preset": "prostate", "psa": "4.7", "height_cm": "178"},
            {"preset": "prostate", "psa": 4.7},
        ),
        (
            "measure",
            {"preset": "kidneys", "psa": "4.7", "height_cm": "178"},
            {"preset": "kidneys", "height_cm": 178.0},
        ),
        (
            "compare-scans",
            {"preset": "liver", "modality": "ct", "lesions": "cyst, tumor"},
            {"preset": "liver", "modality": "ct", "lesions": ["cyst", "tumor"]},
        ),
    ],
)
def test_runner_controls(key: str, values: dict[str, object], expected: dict[str, object]) -> None:
    guide = models.guide_for(key)
    assert models.serialize_control_values(guide, values, is_2d=guide.requires_2d) == expected


@pytest.mark.parametrize("regions", ["none", "all", " ALL ", "None"])
def test_siam_regroup_requires_specific_regions(regions: str) -> None:
    with pytest.raises(ValueError, match="Regroup regions requires naming specific sub-regions"):
        models.serialize_control_values(
            models.guide_for("siam-v4"), {"regions": regions, "regroup_regions": True}
        )


def test_image_export_controls() -> None:
    guide = models.guide_for("biomedparse-v2")
    assert guide.supports_2d and guide.export_2d_format == "png" and not guide.requires_2d
    values = {"modality": "ct", "ct_site": "lung", "instance_segmentation": True}
    assert models.serialize_control_values(guide, values, is_2d=True) == {}
    assert models.guide_for("medsam2").export_2d_format == "jpeg_dir"
    for key in ("flexible-unet", "flexray", "sam3"):
        assert models.guide_for(key).requires_2d


@pytest.mark.parametrize("window", ["3", "0,1,2", "1,1", "3,-1", "a,1", "nan,2", "1,inf"])
def test_invalid_window(window: str) -> None:
    with pytest.raises(ValueError):
        models.serialize_control_values(models.guide_for("medsam2"), {"hu_window": window})


def _outputs(root: Path, model_id: str, **files: tuple[str, str]) -> client.RunArtifacts:
    outputs = {role: str(root / name) for role, (name, _) in files.items()}
    artifacts = {role: {"kind": kind} for role, (_, kind) in files.items()}
    result = client.parse_job(
        {
            "state": "completed",
            "model_id": model_id,
            "result": {"outputs": outputs, "artifacts": artifacts},
        }
    )
    return client.extract_artifacts(result, model_id)


def test_siam_maps_keep_separate_label_spaces(tmp_path: Path) -> None:
    roles = ("regrouped", "lobes", "region_brainstem", "mask")
    files = {role: (f"{role}.nii.gz", "label_map") for role in roles}
    result = _outputs(tmp_path, "siam-v4", **files)
    assert {m.role for m in result.masks} == set(roles)
    assert [m.role for m in result.masks if m.is_primary] == ["mask"]


def test_synthseg_images_and_tables(tmp_path: Path) -> None:
    result = _outputs(
        tmp_path,
        "synthseg",
        mask=("mask.nii.gz", "label_map"),
        volumes=("volumes.csv", "measurement"),
        qc_scores=("qc.csv", "measurement"),
        posteriors=("posteriors.nii.gz", "feature_tensor"),
    )
    assert [m.role for m in result.masks] == ["mask"]
    assert [v.role for v in result.volumes] == ["posteriors"]
    assert {t.role: Path(t.path).name for t in result.tables} == {
        "volumes": "volumes.csv",
        "qc_scores": "qc.csv",
    }


def test_sam_instances_and_union(tmp_path: Path) -> None:
    result = _outputs(
        tmp_path,
        "sam3",
        mask=("masks.npy", "binary_mask"),
        union_mask=("union_mask.png", "binary_mask"),
        detections=("prediction.json", "detection_set"),
    )
    assert [(m.role, m.is_primary, m.is_npy_instances) for m in result.masks] == [
        ("union_mask", True, False),
        ("mask", False, True),
    ]
    assert result.detections_path is None


def test_registration_transform_is_not_a_volume(tmp_path: Path) -> None:
    result = _outputs(
        tmp_path,
        "unigradicon",
        warped_moving=("warped_moving.nii.gz", "registered_image"),
        displacement_field=("displacement_field.nii.gz", "transform"),
        warped_segmentation=("warped_segmentation.nii.gz", "label_map"),
    )
    assert [v.role for v in result.volumes] == ["warped_moving"]
    assert [t.role for t in result.transforms] == ["displacement_field"]
    assert [m.role for m in result.masks] == ["warped_segmentation"]


def test_nodule_detections_are_already_ras(tmp_path: Path) -> None:
    result = _outputs(tmp_path, "lung-nodule", detections=("detections.json", "detection_set"))
    path = tmp_path / "detections.json"
    assert result.detections_path == str(path)
    payload: dict[str, object] = {
        "schema_version": "medmlx.detections.v1",
        "coordinate_space": "image_physical",
        "coordinate_convention": "nifti_ras",
        "source_coordinate_space": "dicom_patient_lps",
        "units": "mm",
        "box_mode": "cccwhd",
        "classes": {"0": "nodule"},
        "detections": [
            {"box": [-15.5, 42, 8, 3, 4, 5], "score": 0.95, "label": 0},
            {"box": [16, -3, 17, 7, 6, 8], "score": 0.71, "label": 0},
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert client.parse_detections_file(path) == [
        client.DetectionBox((-15.5, 42, 8), (3, 4, 5), 0.95, "nodule"),
        client.DetectionBox((16, -3, 17), (7, 6, 8), 0.71, "nodule"),
    ]
    payload["coordinate_convention"] = "dicom_patient_lps"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(client.MedMLXError):
        client.parse_detections_file(path)


def test_measure_mask_label_color_and_report(tmp_path: Path) -> None:
    report = tmp_path / "report.txt"
    report.write_text("Left kidney 143 mL", encoding="utf-8")
    job = client.parse_job(
        {
            "state": "completed",
            "result": {
                "outputs": {
                    "mask": "mask.nii.gz",
                    "measurements_table": "measurements.csv",
                    "report": str(report),
                },
                "artifacts": {
                    "mask": {"kind": "label_map", "labels": [{"value": 3, "name": "kidney_left"}]},
                    "measurements_table": {"kind": "measurement"},
                    "report": {"kind": "report"},
                },
            },
        }
    )
    result = client.extract_artifacts(job, "measure")
    assert result.report_text == "Left kidney 143 mL"
    assert [t.path for t in result.tables] == ["measurements.csv"]
    label = result.masks[0].labels[3]
    assert label.color == anatomical_color("kidney_left", 3)
    assert tuple(round(255 * c) for c in label.color) == (242, 150, 36)
    assert label.terminology and label.terminology.type_code == "64033007"
    assert label.terminology.laterality_code == "7771000"


def test_comparison_keeps_both_timepoints(tmp_path: Path) -> None:
    (tmp_path / "report.txt").write_text("Change +6 mL", encoding="utf-8")
    result = _outputs(
        tmp_path,
        "compare-scans",
        baseline_mask=("baseline_mask.nii.gz", "label_map"),
        followup_mask=("followup_mask.nii.gz", "label_map"),
        aligned_baseline=("aligned_baseline.nii.gz", "registered_image"),
        structures_table=("structures.csv", "measurement"),
        lesions_table=("lesions.csv", "measurement"),
        report=("report.txt", "report"),
    )
    assert {m.role for m in result.masks} == {"baseline_mask", "followup_mask"}
    assert [v.role for v in result.volumes] == ["aligned_baseline"]
    assert {t.role for t in result.tables} == {"structures_table", "lesions_table"}
    assert result.report_text == "Change +6 mL"


def test_nninteractive_session_and_batch_prompts() -> None:
    assert client.nninteractive_point_args((2, 4, 9), False, "out", image_path="ct.nii") == {
        "point": [2, 4, 9],
        "label": 0,
        "output_dir": "out",
        "overwrite": True,
        "image_path": "ct.nii",
    }
    assert client.nninteractive_box_args((2, 4, 9), (5, 4, 12), True, "out") == {
        "box": [[2, 6], [4, 5], [9, 13]],
        "label": 1,
        "output_dir": "out",
        "overwrite": True,
    }
    with pytest.raises(ValueError):
        client.nninteractive_box_args((2, 4, 9), (5, 5, 12), True, "out")
    points = [(2, 4, 9, 0), (3, 1, 7, 1)]
    assert client.nninteractive_batch_args(points) == {
        "points_voxels": [[2, 4, 9], [3, 1, 7]],
        "point_labels": [0, 1],
    }
    mixed = client.nninteractive_batch_args(
        points[:1],
        boxes=[((2, 6), (4, 5), (9, 13), 1)],
        scribble_paths=[("stroke.nii", 0)],
        lasso_paths=[("outline.nii", 1)],
    )
    assert mixed == {
        "prompts": [
            {"point": [2, 4, 9], "label": 0},
            {"box": [[2, 6], [4, 5], [9, 13]], "label": 1},
            {"scribble_path": "stroke.nii", "label": 0},
            {"lasso_path": "outline.nii", "label": 1},
        ]
    }
    with pytest.raises(ValueError):
        client.nninteractive_batch_args([], boxes=[((2, 6), (4, 6), (9, 13), 1)])


def test_prompt_coordinate_systems() -> None:
    assert client.vista3d_prompt_args([(3, 9, 4, 1), (7, 1, 5, 0)]) == {
        "interactive": True,
        "points": [[3, 9, 4], [7, 1, 5]],
        "point_labels": [1, 0],
    }
    box = (20, 10, 100, 70)
    assert client.medsam2_prompt_args(points_xy=[(80, 20, 1)], box_xyxy=box, frame_index=7) == {
        "points_xy_pixels": [[80, 20]],
        "point_labels": [1],
        "frame_index": 7,
        "box_xyxy_pixels": [20, 10, 100, 70],
    }
    assert client.sam3_prompt_args(
        width=200, height=80, points_xy=[(80, 20, False)], box_xyxy=box
    ) == {
        "point_xy_normalized": [[0.4, 0.25]],
        "point_label": [False],
        "box_cxcywh_normalized": [0.3, 0.5, 0.4, 0.75],
        "box_label": True,
    }
    with pytest.raises(ValueError):
        client.sam3_prompt_args(width=200, height=80, box_xyxy=(0, 0, 100, 81))


def test_restricted_staging(tmp_path: Path) -> None:
    root = tmp_path / "root"
    inside, outside = root / "temp", tmp_path / "root-other"
    inside.mkdir(parents=True)
    outside.mkdir()
    assert server.staging_parent(inside, root, restrict_paths=True) == inside
    staging = server.staging_parent(outside, root, restrict_paths=True)
    assert staging.is_dir() and staging.resolve().is_relative_to(root.resolve())
    assert server.staging_parent(outside, root, restrict_paths=False) == outside


@pytest.mark.parametrize("key", ["nnunet-autopet", "nnunet-autopet2023"])
def test_pet_warning_applies_to_suv_channel_only(key: str) -> None:
    warning = models.pet_suv_warning(key, "image_paths.pet", 1200)
    assert warning and "SUV" in warning
    assert models.pet_suv_warning(key, "image_paths.pet", 15) is None
    assert models.pet_suv_warning(key, "image_paths.ct", 1200) is None


def test_installer_targets_compatible_catalog() -> None:
    assert install.is_compatible_version("0.18.0")
    assert install.is_compatible_version("0.18.1")
    assert not install.is_compatible_version("0.17.9")
    assert not install.is_compatible_version("0.19.0")
    extras = install.PACKAGE_SPEC.split("[", 1)[1].split("]", 1)[0].split(",")
    assert {"segment", "vision", "mcp"} <= set(extras)
