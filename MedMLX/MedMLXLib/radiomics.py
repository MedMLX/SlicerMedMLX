"""Prepare MLXRadiomics requests and read per-segment ROI tables or voxel maps."""

from __future__ import annotations

import csv
import json
import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from MedMLXLib.client import JobResult, MedMLXCancelledError, MedMLXError, Status, run_model

RADIOMICS_MODEL_ID = "mlxradiomics"
DEFAULT_FEATURE_CLASSES: tuple[str, ...] = (
    "firstorder",
    "shape",
    "glcm",
    "glrlm",
    "glszm",
    "gldm",
    "ngtdm",
)
VOXEL_DEFAULT_FEATURES: dict[str, tuple[str, ...]] = {"firstorder": ("Mean", "Entropy")}
ROI_ONLY_FAMILIES: frozenset[str] = frozenset(
    {"shape", "localintensity", "momentinvariant", "shape2D"}
)
FEATURE_FAMILY_LABELS: dict[str, str] = {
    "firstorder": "First order",
    "shape": "Shape (3D)",
    "glcm": "GLCM",
    "glrlm": "GLRLM",
    "glszm": "GLSZM",
    "gldm": "GLDM",
    "ngtdm": "NGTDM",
    "intensityhistogram": "Intensity histogram",
    "gldzm": "GLDZM",
    "ivh": "IVH",
    "localintensity": "Local intensity",
    "momentinvariant": "Moment invariants",
    "shape2D": "Shape (2D)",
}
IMAGE_TYPES: tuple[tuple[str, str], ...] = (
    ("Original", "Original"),
    ("Wavelet", "Wavelet"),
    ("LoG", "LoG"),
    ("Square", "Square"),
    ("SquareRoot", "Square root"),
    ("Logarithm", "Logarithm"),
    ("Exponential", "Exponential"),
    ("Gradient", "Gradient"),
)

# mlxradiomics 1.6.0 requires explicit names even when a whole family is selected.
# The runtime lives in the server environment and cannot be imported inside Slicer.
FEATURE_CATALOG: dict[str, tuple[str, ...]] = {
    "firstorder": (
        "Mean",
        "Minimum",
        "Maximum",
        "Range",
        "Variance",
        "Skewness",
        "Kurtosis",
        "Energy",
        "TotalEnergy",
        "RootMeanSquared",
        "Entropy",
        "Uniformity",
        "10Percentile",
        "90Percentile",
        "Median",
        "InterquartileRange",
        "MeanAbsoluteDeviation",
        "RobustMeanAbsoluteDeviation",
        "MedianAbsoluteDeviation",
        "CoefficientOfVariation",
        "QuartileCoefficientOfDispersion",
    ),
    "shape": (
        "MeshVolume",
        "VoxelVolume",
        "SurfaceArea",
        "SurfaceVolumeRatio",
        "Sphericity",
        "Maximum3DDiameter",
        "Maximum2DDiameterSlice",
        "Maximum2DDiameterColumn",
        "Maximum2DDiameterRow",
        "MajorAxisLength",
        "MinorAxisLength",
        "LeastAxisLength",
        "Elongation",
        "Flatness",
        "Compactness1",
        "Compactness2",
        "SphericalDisproportion",
        "Asphericity",
        "VolumeDensityAxisAlignedBoundingBox",
        "AreaDensityAxisAlignedBoundingBox",
        "VolumeDensityApproximateEnclosingEllipsoid",
        "AreaDensityApproximateEnclosingEllipsoid",
        "VolumeDensityOrientedMinimumBoundingBox",
        "AreaDensityOrientedMinimumBoundingBox",
        "VolumeDensityMinimumVolumeEnclosingEllipsoid",
        "AreaDensityMinimumVolumeEnclosingEllipsoid",
        "VolumeDensityConvexHull",
        "AreaDensityConvexHull",
        "CentreOfMassShift",
        "IntegratedIntensity",
        "MoransI",
        "GearysC",
    ),
    "glcm": (
        "Autocorrelation",
        "Contrast",
        "Correlation",
        "DifferenceAverage",
        "JointEnergy",
        "JointEntropy",
        "Id",
        "Idm",
        "JointAverage",
        "ClusterProminence",
        "ClusterShade",
        "ClusterTendency",
        "DifferenceEntropy",
        "DifferenceVariance",
        "Imc1",
        "Imc2",
        "Idmn",
        "Idn",
        "InverseVariance",
        "MaximumProbability",
        "SumAverage",
        "SumEntropy",
        "SumSquares",
        "MCC",
        "Dissimilarity",
        "SumVariance",
    ),
    "glrlm": (
        "ShortRunEmphasis",
        "LongRunEmphasis",
        "GrayLevelNonUniformity",
        "GrayLevelNonUniformityNormalized",
        "RunLengthNonUniformity",
        "RunLengthNonUniformityNormalized",
        "RunPercentage",
        "GrayLevelVariance",
        "RunVariance",
        "RunEntropy",
        "LowGrayLevelRunEmphasis",
        "HighGrayLevelRunEmphasis",
        "ShortRunLowGrayLevelEmphasis",
        "ShortRunHighGrayLevelEmphasis",
        "LongRunLowGrayLevelEmphasis",
        "LongRunHighGrayLevelEmphasis",
    ),
    "glszm": (
        "SmallAreaEmphasis",
        "LargeAreaEmphasis",
        "GrayLevelNonUniformity",
        "GrayLevelNonUniformityNormalized",
        "SizeZoneNonUniformity",
        "SizeZoneNonUniformityNormalized",
        "ZonePercentage",
        "GrayLevelVariance",
        "ZoneVariance",
        "ZoneEntropy",
        "LowGrayLevelZoneEmphasis",
        "HighGrayLevelZoneEmphasis",
        "SmallAreaLowGrayLevelEmphasis",
        "SmallAreaHighGrayLevelEmphasis",
        "LargeAreaLowGrayLevelEmphasis",
        "LargeAreaHighGrayLevelEmphasis",
    ),
    "gldm": (
        "SmallDependenceEmphasis",
        "LargeDependenceEmphasis",
        "GrayLevelNonUniformity",
        "DependenceNonUniformity",
        "DependenceNonUniformityNormalized",
        "GrayLevelVariance",
        "DependenceVariance",
        "DependenceEntropy",
        "LowGrayLevelEmphasis",
        "HighGrayLevelEmphasis",
        "SmallDependenceLowGrayLevelEmphasis",
        "SmallDependenceHighGrayLevelEmphasis",
        "LargeDependenceLowGrayLevelEmphasis",
        "LargeDependenceHighGrayLevelEmphasis",
        "GrayLevelNonUniformityNormalized",
        "DependenceCountEnergy",
        "DependencePercentage",
    ),
    "ngtdm": ("Coarseness", "Contrast", "Busyness", "Complexity", "Strength"),
    "intensityhistogram": (
        "Mean",
        "Variance",
        "Skewness",
        "Kurtosis",
        "Median",
        "Minimum",
        "10Percentile",
        "90Percentile",
        "Maximum",
        "Mode",
        "InterquartileRange",
        "Range",
        "MeanAbsoluteDeviation",
        "RobustMeanAbsoluteDeviation",
        "MedianAbsoluteDeviation",
        "CoefficientOfVariation",
        "QuartileCoefficientOfDispersion",
        "Entropy",
        "Uniformity",
        "MaximumGradient",
        "MaximumGradientGrayLevel",
        "MinimumGradient",
        "MinimumGradientGrayLevel",
    ),
    "gldzm": (
        "SmallDistanceEmphasis",
        "LargeDistanceEmphasis",
        "LowGrayLevelZoneEmphasis",
        "HighGrayLevelZoneEmphasis",
        "SmallDistanceLowGrayLevelEmphasis",
        "SmallDistanceHighGrayLevelEmphasis",
        "LargeDistanceLowGrayLevelEmphasis",
        "LargeDistanceHighGrayLevelEmphasis",
        "GrayLevelNonUniformity",
        "GrayLevelNonUniformityNormalized",
        "ZoneDistanceNonUniformity",
        "ZoneDistanceNonUniformityNormalized",
        "ZonePercentage",
        "GrayLevelVariance",
        "ZoneDistanceVariance",
        "ZoneDistanceEntropy",
    ),
    "ivh": (
        "VolumeAtIntensityFraction10",
        "VolumeAtIntensityFraction90",
        "IntensityAtVolumeFraction10",
        "IntensityAtVolumeFraction90",
        "VolumeFractionDifference",
        "IntensityFractionDifference",
        "AreaUnderIVHCurve",
    ),
    "localintensity": ("LocalIntensityPeak", "GlobalIntensityPeak"),
    "momentinvariant": (
        "IntensityI1",
        "IntensityF2",
        "IntensityI2",
        "IntensityI3",
        "IntensityF3",
        "ShapeI1",
        "ShapeF2",
        "ShapeI2",
        "ShapeI3",
        "ShapeF3",
    ),
    "shape2D": (
        "MeshSurface",
        "PixelSurface",
        "Perimeter",
        "PerimeterSurfaceRatio",
        "Sphericity",
        "MaximumDiameter",
        "MajorAxisLength",
        "MinorAxisLength",
        "Elongation",
    ),
}


# PyRadiomics feature subset per default class (107 total: mlxradiomics' 93 defaults plus
# 14 standard 3D shape features). IBSI extras—including quadratic-cost MoransI/GearysC—remain
# available in FEATURE_CATALOG via explicit feature names, Options JSON, or Params YAML.
DEFAULT_CLASS_FEATURES: dict[str, tuple[str, ...]] = {
    "firstorder": (
        "Mean",
        "Minimum",
        "Maximum",
        "Range",
        "Variance",
        "Skewness",
        "Kurtosis",
        "Energy",
        "TotalEnergy",
        "RootMeanSquared",
        "Entropy",
        "Uniformity",
        "10Percentile",
        "90Percentile",
        "Median",
        "InterquartileRange",
        "MeanAbsoluteDeviation",
        "RobustMeanAbsoluteDeviation",
    ),
    "shape": (
        "MeshVolume",
        "VoxelVolume",
        "SurfaceArea",
        "SurfaceVolumeRatio",
        "Sphericity",
        "Maximum3DDiameter",
        "Maximum2DDiameterSlice",
        "Maximum2DDiameterColumn",
        "Maximum2DDiameterRow",
        "MajorAxisLength",
        "MinorAxisLength",
        "LeastAxisLength",
        "Elongation",
        "Flatness",
    ),
    "glcm": (
        "Autocorrelation",
        "Contrast",
        "Correlation",
        "DifferenceAverage",
        "JointEnergy",
        "JointEntropy",
        "Id",
        "Idm",
        "JointAverage",
        "ClusterProminence",
        "ClusterShade",
        "ClusterTendency",
        "DifferenceEntropy",
        "DifferenceVariance",
        "Imc1",
        "Imc2",
        "Idmn",
        "Idn",
        "InverseVariance",
        "MaximumProbability",
        "SumAverage",
        "SumEntropy",
        "SumSquares",
        "MCC",
    ),
    "glrlm": FEATURE_CATALOG["glrlm"],
    "glszm": FEATURE_CATALOG["glszm"],
    "gldm": (
        "SmallDependenceEmphasis",
        "LargeDependenceEmphasis",
        "GrayLevelNonUniformity",
        "DependenceNonUniformity",
        "DependenceNonUniformityNormalized",
        "GrayLevelVariance",
        "DependenceVariance",
        "DependenceEntropy",
        "LowGrayLevelEmphasis",
        "HighGrayLevelEmphasis",
        "SmallDependenceLowGrayLevelEmphasis",
        "SmallDependenceHighGrayLevelEmphasis",
        "LargeDependenceLowGrayLevelEmphasis",
        "LargeDependenceHighGrayLevelEmphasis",
    ),
    "ngtdm": FEATURE_CATALOG["ngtdm"],
}


@dataclass(frozen=True)
class RadiomicsConfig:
    """Manual extraction settings or a server-side parameter file."""

    voxel: bool = False
    feature_classes: tuple[str, ...] = DEFAULT_FEATURE_CLASSES
    explicit_features: dict[str, tuple[str, ...]] | None = None
    image_types: tuple[str, ...] = ("Original",)
    log_sigmas: tuple[float, ...] = ()
    bin_width: float | None = None
    resampled_spacing: tuple[float, float, float] | None = None
    kernel_radius: int | None = None
    params_path: str | None = None
    extra_options: dict[str, object] = field(default_factory=lambda: {})


@dataclass(frozen=True)
class SegmentMask:
    name: str
    mask_path: str
    label: int = 1


@dataclass(frozen=True)
class RadiomicsRow:
    volume: str
    segment: str
    label: int
    features: dict[str, str]


@dataclass(frozen=True)
class VoxelMap:
    segment: str
    feature: str
    path: str


@dataclass(frozen=True)
class RadiomicsRunResult:
    voxel: bool
    rows: tuple[RadiomicsRow, ...] = ()
    maps: tuple[VoxelMap, ...] = ()
    failures: tuple[tuple[str, str], ...] = ()


def _positive(value: object, name: str) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a finite positive number.")


def parse_float_tuple(
    text: str, *, expected_len: int | None = None, name: str = "value"
) -> tuple[float, ...]:
    """Parse positive finite numbers separated by spaces or commas."""
    try:
        values = tuple(float(token) for token in text.replace(",", " ").split())
    except ValueError as error:
        raise ValueError(f"Enter numbers for {name}.") from error
    if not values or (expected_len is not None and len(values) != expected_len):
        count = expected_len if expected_len is not None else "one or more"
        raise ValueError(f"Enter {count} values for {name}.")
    for value in values:
        _positive(value, name)
    return values


def _check_feature(family: str, name: object) -> None:
    if family not in FEATURE_CATALOG:
        raise ValueError(f"Unknown feature family: {family}.")
    if name not in FEATURE_CATALOG[family]:
        raise ValueError(f"Unknown feature: {family}_{name}.")


def parse_explicit_features(text: str) -> dict[str, tuple[str, ...]] | None:
    """Group family_Feature names in selection order, ignoring duplicates."""
    if not text.strip():
        return None
    groups: dict[str, list[str]] = {}
    for item in text.replace(";", ",").split(","):
        family, sep, name = item.strip().partition("_")
        if not sep or not family or not name:
            raise ValueError("Enter features as family_Feature, for example firstorder_Mean.")
        _check_feature(family, name)
        names = groups.setdefault(family, [])
        if name not in names:
            names.append(name)
    return {family: tuple(names) for family, names in groups.items()}


def _mapping(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object.")
    return cast("dict[str, object]", value)


def _sequence(value: object, name: str) -> Sequence[object]:
    if not isinstance(value, (tuple, list)) or not value:
        raise ValueError(f"Provide at least one value for {name}.")
    return cast("Sequence[object]", value)


def _manual_params(config: RadiomicsConfig, extra: dict[str, object]) -> dict[str, object]:
    # Merge by section before validation so advanced options cannot bypass the UI checks,
    # while allowing Options to narrow featureClass or add runtime-supported filter types.
    result: dict[str, object] = {**extra}

    if "featureClass" in extra and extra["featureClass"] is None:
        result.pop("featureClass", None)
    else:
        classes: dict[str, object] = {}
        if "featureClass" in extra:
            classes.update(_mapping(extra["featureClass"], "featureClass"))
        elif config.explicit_features is not None:
            classes.update(config.explicit_features)
        else:
            for family in config.feature_classes:
                if family not in FEATURE_CATALOG:
                    raise ValueError(f"Unknown feature family: {family}.")
                classes[family] = DEFAULT_CLASS_FEATURES.get(family, FEATURE_CATALOG[family])
        if not classes:
            raise ValueError("Select at least one radiomics feature.")
        for family, selection in classes.items():
            if config.voxel and family in ROI_ONLY_FAMILIES:
                raise ValueError(f"{family} is available only for ROI extraction, not voxel maps.")
            names = _sequence(selection, family)
            for name in names:
                _check_feature(family, name)
            classes[family] = list(names)
        result["featureClass"] = classes

    if "imageType" in extra and extra["imageType"] is None:
        result.pop("imageType", None)
    else:
        known_ui_images = dict(IMAGE_TYPES)
        images: dict[str, object] = {}
        for kind in config.image_types:
            if kind not in known_ui_images:
                raise ValueError(f"Unknown image type: {kind}.")
            images[kind] = {"sigma": list(config.log_sigmas)} if kind == "LoG" else {}
        if "imageType" in extra:
            for kind, raw in _mapping(extra["imageType"], "imageType").items():
                if not kind.strip():
                    raise ValueError("Image type names cannot be empty.")
                override = {} if raw is None else _mapping(raw, kind)
                if kind == "LoG" and "LoG" in images:
                    base_log = _mapping(images["LoG"], "LoG")
                    images["LoG"] = {**base_log, **override}
                else:
                    images[kind] = override
        if not images:
            raise ValueError("Select at least one image type.")
        for kind, options in images.items():
            params = _mapping(options, kind)
            if kind == "LoG":
                for sigma in _sequence(params.get("sigma"), "LoG sigma"):
                    _positive(sigma, "LoG sigma")
        result["imageType"] = images

    setting: dict[str, object] = {}
    if config.bin_width is not None:
        setting["binWidth"] = config.bin_width
    if config.resampled_spacing is not None:
        # The runtime expects ITK (x, y, z) order even for arrays indexed by (z, y, x).
        setting["resampledPixelSpacing"] = list(config.resampled_spacing)
    if config.kernel_radius is not None:
        setting["kernelRadius"] = config.kernel_radius
    if "setting" in extra and extra["setting"] is not None:
        setting.update(_mapping(extra["setting"], "setting"))
    if "label" in setting:
        raise ValueError("Mask labels come from the segment list and cannot be set in Options.")
    if "binWidth" in setting and setting.get("binCount") is None:
        _positive(setting["binWidth"], "binWidth")
    if "resampledPixelSpacing" in setting and setting["resampledPixelSpacing"] is not None:
        spacing = _sequence(setting["resampledPixelSpacing"], "resampledPixelSpacing")
        if len(spacing) != 3:
            raise ValueError("resampledPixelSpacing requires three values (x, y, z).")
        for size in spacing:
            _positive(size, "resampledPixelSpacing")
    if "kernelRadius" in setting:
        radius = setting["kernelRadius"]
        if not config.voxel or type(radius) is not int or radius < 1:
            raise ValueError("kernelRadius must be a positive integer in voxel mode only.")

    if setting:
        result["setting"] = setting
    else:
        result.pop("setting", None)
    return result


def build_radiomics_params(config: RadiomicsConfig) -> dict[str, object]:
    """Expand manual family selections into explicit MLXRadiomics parameters."""
    return _manual_params(config, {})


def build_radiomics_arguments(
    image_path: str,
    mask_path: str,
    output_dir: str,
    config: RadiomicsConfig,
    *,
    label: int | None = None,
) -> dict[str, object]:
    """Keep each segment's paths, label and extraction mode under the caller's control."""
    arguments = config.extra_options.copy()
    for key in ("image_path", "mask_path", "output_dir", "label", "overwrite"):
        if key in arguments:
            raise ValueError(f"{key} is reserved and cannot be set in Options.")
    if arguments.get("voxel", config.voxel) is not config.voxel:
        raise ValueError("voxel must be a boolean matching the selected extraction mode.")
    if config.params_path is not None and "params_path" in arguments:
        raise ValueError("Specify params_path only once.")
    params_path = arguments.get("params_path", config.params_path)
    if params_path is not None:
        if "params" in arguments:
            raise ValueError("Use only one of params and params_path.")
        if not isinstance(params_path, str) or not params_path.strip():
            raise ValueError("params_path must be a nonempty file path.")
        arguments["params_path"] = params_path
    else:
        arguments.pop("params_path", None)
        arguments["params"] = _manual_params(
            config, _mapping(arguments.get("params", {}), "params")
        )
    arguments.update(
        image_path=image_path,
        mask_path=mask_path,
        output_dir=output_dir,
        voxel=config.voxel,
        overwrite=True,
    )
    if label is not None:
        arguments["label"] = label
    return arguments


def format_feature_value(value: object) -> str:
    """Keep the report's named non-finite values and numeric precision for display."""
    if isinstance(value, str) and value in ("NaN", "Infinity", "-Infinity"):
        return value
    if type(value) is int:
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return f"{value:.12g}"
    raise ValueError("Expected a numeric radiomics feature or NaN, Infinity or -Infinity.")


def _read_report(path: Path) -> dict[str, str]:
    report = _mapping(json.loads(path.read_text(encoding="utf-8")), "features.json")
    if report.get("schema_version") != 2 or report.get("mode", "roi") != "roi":
        raise ValueError("Expected a schema-2 ROI report.")
    features = _mapping(report.get("features"), "features")
    _mapping(report.get("details"), "details")
    if not features or any(not key.strip() for key in features):
        raise ValueError("Expected named features in the ROI report.")
    return {name: format_feature_value(value) for name, value in features.items()}


def parse_roi_result(
    result: JobResult, *, volume_name: str, segment_name: str, label: int
) -> RadiomicsRow:
    """Read the runtime's authoritative schema-2 ROI report."""
    report = result.outputs.get("features")
    if not report:
        raise MedMLXError("The run produced no ROI features.json report.")
    try:
        features = _read_report(Path(report))
    except (OSError, ValueError) as error:
        raise MedMLXError(f"Could not read ROI features from {report}: {error}") from error
    return RadiomicsRow(volume_name, segment_name, label, features)


def parse_voxel_result(result: JobResult, *, segment_name: str) -> tuple[VoxelMap, ...]:
    """Return only scalar NIfTI maps, in feature-name order."""
    maps = tuple(
        VoxelMap(segment_name, role, path)
        for role, path in sorted(result.outputs.items())
        if result.artifacts.get(role, {}).get("kind") == "scalar_field"
        and path.lower().endswith((".nii", ".nii.gz"))
    )
    if not maps:
        raise MedMLXError("The run produced no scalar NIfTI voxel maps.")
    return maps


def table_columns_and_rows(rows: Sequence[RadiomicsRow]) -> tuple[list[str], list[list[str]]]:
    """Align features in first-seen order, leaving missing measurements blank."""
    names = list(dict.fromkeys(name for row in rows for name in row.features))
    return ["Volume", "Segment", "Label", *names], [
        [row.volume, row.segment, str(row.label), *(row.features.get(name, "") for name in names)]
        for row in rows
    ]


def _csv_text(text: str) -> str:
    # Only text cells need escaping. Negative measurements must remain numeric.
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text


def write_radiomics_csv(path: Path, rows: Sequence[RadiomicsRow]) -> None:
    """Export the Slicer table with numeric labels and feature values."""
    columns, data = table_columns_and_rows(rows)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(map(_csv_text, columns))
        for volume, segment, *values in data:
            writer.writerow([_csv_text(volume), _csv_text(segment), *values])


def run_radiomics(
    endpoint: str,
    image_path: str,
    volume_name: str,
    segments: Sequence[SegmentMask],
    output_root: Path,
    config: RadiomicsConfig,
    cancel: threading.Event,
    on_status: Status,
) -> RadiomicsRunResult:
    """Run one job per mask, keeping finished segments if a later segment fails."""
    total = len(segments)
    if not total:
        raise ValueError("Select at least one segment.")
    rows: list[RadiomicsRow] = []
    maps: list[VoxelMap] = []
    failures: list[tuple[str, str]] = []
    for idx, seg in enumerate(segments):
        if cancel.is_set():
            raise MedMLXCancelledError("Radiomics extraction was cancelled.")
        arguments = build_radiomics_arguments(
            image_path, seg.mask_path, str(output_root / f"seg_{idx:03d}"), config, label=seg.label
        )
        title = f"Extracting {seg.name} ({idx + 1}/{total})"
        last_fraction = 0.0

        def seg_status(
            message: str, fraction: float | None, index: int = idx, prefix: str = title
        ) -> None:
            nonlocal last_fraction
            if fraction is not None:
                last_fraction = max(last_fraction, min(max(fraction, 0.0), 1.0))
            on_status(
                f"{prefix}: {message}" if message else prefix, (index + last_fraction) / total
            )

        try:
            result = run_model(endpoint, RADIOMICS_MODEL_ID, arguments, cancel, seg_status)
            if cancel.is_set():
                raise MedMLXCancelledError("Radiomics extraction was cancelled.")
            if config.voxel:
                maps.extend(parse_voxel_result(result, segment_name=seg.name))
            else:
                rows.append(
                    parse_roi_result(
                        result, volume_name=volume_name, segment_name=seg.name, label=seg.label
                    )
                )
        except MedMLXCancelledError:
            raise
        except MedMLXError as error:
            failures.append((seg.name, str(error)))
        on_status(title, (idx + 1) / total)
    if not rows and not maps:
        if len(failures) == 1:
            name, detail = failures[0]
            raise MedMLXError(f"{name}: {detail}")
        details = "\n".join(f"{name}: {detail}" for name, detail in failures)
        raise MedMLXError(f"Extraction failed for all {total} segments.\n{details}")
    return RadiomicsRunResult(config.voxel, tuple(rows), tuple(maps), tuple(failures))
