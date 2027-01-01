"""Radiomics requests, server artifacts and per-segment extraction."""

from __future__ import annotations

import csv
import json
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest

from MedMLXLib.client import JobResult, MedMLXCancelledError, MedMLXError, Status
from MedMLXLib.radiomics import (
    VOXEL_DEFAULT_FEATURES,
    RadiomicsConfig,
    RadiomicsRow,
    SegmentMask,
    VoxelMap,
    build_radiomics_arguments,
    build_radiomics_params,
    format_feature_value,
    parse_explicit_features,
    parse_float_tuple,
    parse_roi_result,
    parse_voxel_result,
    run_radiomics,
    table_columns_and_rows,
    write_radiomics_csv,
)


def test_spacing_and_feature_text_preserve_order() -> None:
    assert parse_float_tuple("0.5, 1  2e-1", expected_len=3) == (0.5, 1, 0.2)
    assert parse_explicit_features("  ") is None
    assert parse_explicit_features(
        "firstorder_Entropy, glcm_MCC; firstorder_Mean; firstorder_Entropy"
    ) == {"firstorder": ("Entropy", "Mean"), "glcm": ("MCC",)}


@pytest.mark.parametrize("text", ["", "1 2", "bad 2 3", "0 1 2", "-1 2 3", "1 inf 2", "1 2 nan"])
def test_invalid_spacing_text_identifies_field(text: str) -> None:
    with pytest.raises(ValueError, match="spacing"):
        parse_float_tuple(text, expected_len=3, name="spacing")


@pytest.mark.parametrize("text", ["Mean", "unknown_Mean", "glcm_Mean", "firstorder_", ";"])
def test_invalid_feature_text(text: str) -> None:
    with pytest.raises(ValueError):
        parse_explicit_features(text)


def test_default_roi_expands_every_family_to_pyradiomics_features() -> None:
    params = build_radiomics_params(RadiomicsConfig())
    classes = cast("dict[str, list[str]]", params["featureClass"])
    assert {key: len(names) for key, names in classes.items()} == {
        "firstorder": 18,
        "shape": 14,
        "glcm": 24,
        "glrlm": 16,
        "glszm": 16,
        "gldm": 14,
        "ngtdm": 5,
    }
    assert sum(len(names) for names in classes.values()) == 107
    assert classes["ngtdm"] == ["Coarseness", "Contrast", "Busyness", "Complexity", "Strength"]
    assert "MeshVolume" in classes["shape"]
    assert "MoransI" not in classes["shape"]
    assert params["imageType"] == {"Original": {}}
    assert "setting" not in params


def test_options_can_narrow_classes_merge_log_and_use_advanced_image_types() -> None:
    config = RadiomicsConfig(
        image_types=("Original", "LoG"),
        log_sigmas=(1.0, 2.0),
        extra_options={
            "params": {
                "featureClass": {"glcm": ["MCC"], "shape": ["MoransI"]},
                "imageType": {
                    "LoG": {"padding": "mirror"},
                    "LBP2D": None,
                    "Wavelet": None,
                },
                "setting": {"resampledPixelSpacing": None, "binCount": 32, "binWidth": 0},
            }
        },
    )
    args = build_radiomics_arguments("image", "mask", "out", config)
    params = cast("dict[str, object]", args["params"])
    assert params["featureClass"] == {"glcm": ["MCC"], "shape": ["MoransI"]}
    assert params["imageType"] == {
        "Original": {},
        "LoG": {"sigma": [1.0, 2.0], "padding": "mirror"},
        "LBP2D": {},
        "Wavelet": {},
    }
    assert params["setting"] == {
        "resampledPixelSpacing": None,
        "binCount": 32,
        "binWidth": 0,
    }


def test_null_sections_in_options_defer_to_runtime_defaults() -> None:
    config = RadiomicsConfig(
        extra_options={"params": {"featureClass": None, "imageType": None}},
    )
    args = build_radiomics_arguments("image", "mask", "out", config)
    assert args["params"] == {}


def test_explicit_voxel_request_merges_settings_in_itk_order() -> None:
    config = RadiomicsConfig(
        voxel=True,
        explicit_features=VOXEL_DEFAULT_FEATURES,
        image_types=("Original", "LoG"),
        log_sigmas=(0.5, 1.5),
        resampled_spacing=(0.7, 0.8, 1.5),
        kernel_radius=2,
        bin_width=20,
        extra_options={
            "params": {"setting": {"correctMask": True}},
            "scratch_dir": "scratch",
            "max_scratch_mib": 2048,
        },
    )
    assert build_radiomics_arguments("image", "mask", "out", config, label=3) == {
        "image_path": "image",
        "mask_path": "mask",
        "output_dir": "out",
        "voxel": True,
        "overwrite": True,
        "label": 3,
        "scratch_dir": "scratch",
        "max_scratch_mib": 2048,
        "params": {
            "featureClass": {"firstorder": ["Mean", "Entropy"]},
            "imageType": {"Original": {}, "LoG": {"sigma": [0.5, 1.5]}},
            "setting": {
                "binWidth": 20,
                "resampledPixelSpacing": [0.7, 0.8, 1.5],
                "kernelRadius": 2,
                "correctMask": True,
            },
        },
    }


@pytest.mark.parametrize("family", ["shape", "localintensity", "momentinvariant", "shape2D"])
def test_roi_only_families_rejected_for_voxel_maps(family: str) -> None:
    with pytest.raises(ValueError, match=family):
        build_radiomics_params(RadiomicsConfig(voxel=True, feature_classes=(family,)))


@pytest.mark.parametrize(
    "config",
    [
        RadiomicsConfig(feature_classes=()),
        RadiomicsConfig(feature_classes=("missing",)),
        RadiomicsConfig(explicit_features={}),
        RadiomicsConfig(explicit_features={"glcm": ()}),
        RadiomicsConfig(explicit_features={"glcm": ("Mean",)}),
        RadiomicsConfig(image_types=()),
        RadiomicsConfig(image_types=("Fake",)),
        RadiomicsConfig(image_types=("LoG",)),
        RadiomicsConfig(image_types=("LoG",), log_sigmas=(0.5, -1)),
        RadiomicsConfig(image_types=("LoG",), log_sigmas=(float("inf"),)),
        RadiomicsConfig(resampled_spacing=(1, float("nan"), 1)),
        RadiomicsConfig(bin_width=0),
        RadiomicsConfig(bin_width=float("inf")),
        RadiomicsConfig(kernel_radius=1),
        RadiomicsConfig(voxel=True, explicit_features=VOXEL_DEFAULT_FEATURES, kernel_radius=0),
        RadiomicsConfig(voxel=True, explicit_features=VOXEL_DEFAULT_FEATURES, kernel_radius=True),
    ],
)
def test_invalid_manual_parameters(config: RadiomicsConfig) -> None:
    with pytest.raises(ValueError):
        build_radiomics_params(config)


@pytest.mark.parametrize("via_options", [False, True])
def test_parameter_file_replaces_manual_selection(via_options: bool) -> None:
    config = RadiomicsConfig(
        feature_classes=(),
        params_path=None if via_options else "extract.yml",
        extra_options={"params_path": "extract.yml"} if via_options else {},
    )
    args = build_radiomics_arguments("image", "mask", "out", config)
    assert args["params_path"] == "extract.yml"
    assert "params" not in args and "label" not in args


@pytest.mark.parametrize(
    "config",
    [
        RadiomicsConfig(params_path="file.yml", extra_options={"params": {}}),
        RadiomicsConfig(extra_options={"params_path": "file.yml", "params": {}}),
        RadiomicsConfig(extra_options={"voxel": "false"}),
        RadiomicsConfig(extra_options={"voxel": True}),
        RadiomicsConfig(extra_options={"image_path": "other"}),
        RadiomicsConfig(extra_options={"mask_path": "other"}),
        RadiomicsConfig(extra_options={"output_dir": "other"}),
        RadiomicsConfig(extra_options={"label": 2}),
        RadiomicsConfig(extra_options={"overwrite": False}),
        RadiomicsConfig(extra_options={"params": {"setting": {"label": 2}}}),
        RadiomicsConfig(extra_options={"params": {"featureClass": {"glcm": []}}}),
        RadiomicsConfig(extra_options={"params": {"setting": {"kernelRadius": 3}}}),
        RadiomicsConfig(extra_options={"params": {"setting": {"resampledPixelSpacing": [1, 2]}}}),
    ],
)
def test_options_cannot_bypass_request_validation(config: RadiomicsConfig) -> None:
    with pytest.raises(ValueError):
        build_radiomics_arguments("image", "mask", "out", config)


def _report(path: Path, mean: float) -> JobResult:
    payload = {
        "schema_version": 2,
        "mode": "roi",
        "features": {"original_firstorder_Mean": mean, "original_firstorder_Entropy": "NaN"},
        "details": {"feature_count": 2},
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return JobResult({"features": str(path)}, {})


def test_roi_reads_schema_two_and_refuses_corrupt_report_even_with_csv(tmp_path: Path) -> None:
    report = tmp_path / "features.json"
    table = tmp_path / "features.csv"
    table.write_text("mean\n-7.25\n", encoding="utf-8")
    result = _report(report, 1.123456789012345)
    result.outputs["features_table"] = str(table)
    row = parse_roi_result(result, volume_name="CT", segment_name="Liver", label=5)
    assert row == RadiomicsRow(
        "CT",
        "Liver",
        5,
        {"original_firstorder_Mean": "1.12345678901", "original_firstorder_Entropy": "NaN"},
    )
    report.write_text(
        '{"schema_version": 3, "features": {"a": 1}, "details": {}}', encoding="utf-8"
    )
    with pytest.raises(MedMLXError, match="schema-2"):
        parse_roi_result(result, volume_name="CT", segment_name="Liver", label=5)


def test_feature_values_keep_integers_and_named_nonfinite_strings() -> None:
    assert format_feature_value(10**20 + 1) == "100000000000000000001"
    for value in ("NaN", "Infinity", "-Infinity"):
        assert format_feature_value(value) == value
    for invalid in (True, None, "n/a", [1.0]):
        with pytest.raises(ValueError):
            format_feature_value(invalid)


@pytest.mark.parametrize(
    "text",
    [
        "invalid JSON",
        '{"schema_version": 1, "features": {"a": 1}, "details": {}}',
        '{"schema_version": 2, "features": {}, "details": {}}',
        '{"schema_version": 2, "features": {"a": true}, "details": {}}',
        '{"schema_version": 2, "features": {"a": 1}, "details": []}',
    ],
)
def test_malformed_roi_outputs_raise_medmlx_errors(tmp_path: Path, text: str) -> None:
    path = tmp_path / "features.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(MedMLXError):
        parse_roi_result(
            JobResult({"features": str(path)}, {}), volume_name="CT", segment_name="A", label=1
        )


def test_missing_outputs_are_errors() -> None:
    with pytest.raises(MedMLXError):
        parse_roi_result(JobResult({}, {}), volume_name="CT", segment_name="A", label=1)
    with pytest.raises(MedMLXError):
        parse_voxel_result(JobResult({"x": "x.nii"}, {}), segment_name="A")


def test_table_aligns_features_and_csv_protects_text_without_quoting_numbers(
    tmp_path: Path,
) -> None:
    rows = [
        RadiomicsRow("Café, CT", "=SUM(1)", 1, {"mean": "-2.5", "energy": "3"}),
        RadiomicsRow("MRI", "B", 4, {"energy": "4", "entropy": "NaN"}),
    ]
    header, data = table_columns_and_rows(rows)
    assert header == ["Volume", "Segment", "Label", "mean", "energy", "entropy"]
    assert data == [
        ["Café, CT", "=SUM(1)", "1", "-2.5", "3", ""],
        ["MRI", "B", "4", "", "4", "NaN"],
    ]
    path = tmp_path / "table.csv"
    write_radiomics_csv(path, rows)
    with path.open(encoding="utf-8", newline="") as stream:
        assert list(csv.reader(stream)) == [
            header,
            ["Café, CT", "'=SUM(1)", "1", "-2.5", "3", ""],
            data[1],
        ]


def test_run_preserves_segment_labels_paths_and_overall_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cancel = threading.Event()
    requests: list[Mapping[str, object]] = []
    progress: list[tuple[str, float | None]] = []

    def run(
        endpoint: str,
        model: str,
        arguments: Mapping[str, object],
        event: threading.Event,
        status: Status,
    ) -> JobResult:
        assert (endpoint, model, event) == ("local", "mlxradiomics", cancel)
        requests.append(arguments)
        status("Starting", None)
        status("Computing", 0.5)
        status("Writing", None)
        directory = Path(str(arguments["output_dir"]))
        directory.mkdir(exist_ok=True)
        return _report(directory / "features.json", len(requests) * 1.5)

    monkeypatch.setattr("MedMLXLib.radiomics.run_model", run)
    segments = [SegmentMask("Left", "a", 3), SegmentMask("Right", "b")]
    result = run_radiomics(
        "local",
        "image",
        "CT",
        segments,
        tmp_path,
        RadiomicsConfig(),
        cancel,
        lambda message, fraction: progress.append((message, fraction)),
    )
    assert [(r["mask_path"], r["label"], r["output_dir"]) for r in requests] == [
        ("a", 3, str(tmp_path / "seg_000")),
        ("b", 1, str(tmp_path / "seg_001")),
    ]
    assert not result.voxel and not result.maps and not result.failures
    assert [(r.segment, r.label, r.features["original_firstorder_Mean"]) for r in result.rows] == [
        ("Left", 3, "1.5"),
        ("Right", 1, "3"),
    ]
    assert ("Extracting Left (1/2): Computing", 0.25) in progress
    assert ("Extracting Right (2/2): Computing", 0.75) in progress
    assert [fraction for _, fraction in progress] == [0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1]


def test_partial_segment_failure_keeps_completed_rows_and_names_failed_segment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def run(
        _endpoint: str,
        _model: str,
        arguments: Mapping[str, object],
        _event: threading.Event,
        _status: Status,
    ) -> JobResult:
        if arguments["mask_path"] == "bad":
            raise MedMLXError("mask contains no voxels with label 1")
        directory = Path(str(arguments["output_dir"]))
        directory.mkdir(exist_ok=True)
        return _report(directory / "features.json", 42.0)

    monkeypatch.setattr("MedMLXLib.radiomics.run_model", run)
    result = run_radiomics(
        "local",
        "image",
        "CT",
        [SegmentMask("Liver", "good"), SegmentMask("Tiny lesion", "bad")],
        tmp_path,
        RadiomicsConfig(),
        threading.Event(),
        lambda _m, _f: None,
    )
    assert [row.segment for row in result.rows] == ["Liver"]
    assert result.failures == (("Tiny lesion", "mask contains no voxels with label 1"),)

    with pytest.raises(MedMLXError, match="Tiny lesion: mask contains no voxels"):
        run_radiomics(
            "local",
            "image",
            "CT",
            [SegmentMask("Tiny lesion", "bad")],
            tmp_path / "all_bad",
            RadiomicsConfig(),
            threading.Event(),
            lambda _m, _f: None,
        )


def test_voxel_run_filters_and_sorts_maps_and_stops_between_segments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cancel = threading.Event()
    masks: list[object] = []

    def run(
        endpoint: str,
        model: str,
        arguments: Mapping[str, object],
        event: threading.Event,
        status: Status,
    ) -> JobResult:
        masks.append(arguments["mask_path"])
        return JobResult(
            {"mean": "m.nii.gz", "entropy": "e.nii", "mask": "label.nii", "raw": "map.npy"},
            {
                "mean": {"kind": "scalar_field"},
                "entropy": {"kind": "scalar_field"},
                "mask": {"kind": "label_map"},
                "raw": {"kind": "scalar_field"},
            },
        )

    def stop_after_first(message: str, fraction: float | None) -> None:
        if fraction == 0.5:
            cancel.set()

    monkeypatch.setattr("MedMLXLib.radiomics.run_model", run)
    segments = [SegmentMask("A", "a"), SegmentMask("B", "b")]
    config = RadiomicsConfig(voxel=True, explicit_features=VOXEL_DEFAULT_FEATURES)
    result = run_radiomics(
        "local", "image", "CT", segments[:1], tmp_path, config, cancel, stop_after_first
    )
    assert result.voxel and not result.rows
    assert result.maps == (VoxelMap("A", "entropy", "e.nii"), VoxelMap("A", "mean", "m.nii.gz"))
    masks.clear()
    with pytest.raises(MedMLXCancelledError):
        run_radiomics("local", "image", "CT", segments, tmp_path, config, cancel, stop_after_first)
    assert masks == ["a"]
    with pytest.raises(ValueError):
        run_radiomics("local", "image", "CT", [], tmp_path, config, cancel, stop_after_first)
