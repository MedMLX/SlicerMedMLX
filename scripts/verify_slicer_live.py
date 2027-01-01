"""Run in a fresh Slicer process, from the extension root.

Slicer --no-main-window --testing --additional-module-paths MedMLX \
    --python-script scripts/verify_slicer_live.py [--live] [--ct-path CT.nii] [--test-interactive]

Offline checks use only synthetic inputs. Live mode uses Slicer's CTChest sample
unless given a local scan, and may download weights. An explicit --endpoint
selects an existing server. Otherwise the local install can start one on demand.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import threading
import traceback
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk
import slicer
import vtk


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def passed(name):
    print(f"PASS {name}", flush=True)


def verify_module():
    import MedMLX

    module = slicer.modules.medmlx
    expected = Path(__file__).resolve().parents[1] / "MedMLX" / "MedMLX.py"
    require(Path(module.path).resolve() == expected, f"Unexpected module path {module.path}")
    MedMLX.MedMLXTest().runTest()

    # Read through a second logic instance before the widget can change the scene.
    logic = MedMLX.MedMLXLogic()
    node = logic.getParameterNode()
    logic.setDefaultParameters(node)
    require(node.GetParameter("Category") == "all", "Wrong default category")
    node.SetParameter("Model", "nninteractive")
    node.SetParameter("Category", "interactive")
    second = MedMLX.MedMLXLogic()
    restored = second.getParameterNode()
    second.setDefaultParameters(restored)
    require(restored.GetID() == node.GetID(), "Parameter node was not reused")
    require(restored.GetParameter("Model") == "nninteractive", "Selected model lost")
    require(restored.GetParameter("Category") == "interactive", "Category reset")

    # The Qt testingEnabled slot is read-only. For a launch without --testing,
    # override only this query while Slicer constructs the real module widget.
    app = slicer.app

    class TestingApp:
        def testingEnabled(self):
            return True

        def __getattr__(self, name):
            return getattr(app, name)

    testing = nullcontext() if app.testingEnabled() else patch.object(slicer, "app", TestingApp())
    with testing:
        widget = module.widgetRepresentation().self()
        app.processEvents()
        require(isinstance(widget, MedMLX.MedMLXWidget), "Widget setup failed")
        require(widget.layout.count() > 0 and widget.runCard, "Incomplete module panel")
        require(not widget._busy, "Widget launched a background task during testing")
        require(not widget.server.owned, "The widget started a server during testing")


def verify_effect():
    factory = slicer.qSlicerSegmentEditorEffectFactory.instance()
    names = [effect.name for effect in factory.registeredEffects()]
    require("MedMLX" in names, f"MedMLX absent from registered effects {names}")
    editor = slicer.qMRMLSegmentEditorWidget()
    node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentEditorNode")
    try:
        editor.setMRMLSegmentEditorNode(node)
        editor.setMRMLScene(slicer.mrmlScene)
        effect = editor.effectByName("MedMLX")
        require(effect and effect.self() is not None, "Segment Editor could not clone MedMLX")
    finally:
        editor.setMRMLScene(None)
        editor.deleteLater()
        slicer.mrmlScene.RemoveNode(node)


def verify_geometry(root):
    from MedMLXLib import client, slicer_io

    data = np.zeros((13, 19, 23), dtype=np.uint8)
    data[3:6, 5:9, 6:10] = 1
    data[6:9, 9:12, 11:14] = 2
    data[4:8, 6:8, 15:17] = 3
    reference = slicer.util.addVolumeFromArray(data)
    reference.SetOrigin(-30, 12, -18)
    reference.SetSpacing(1.5, 2.0, 3.0)
    full = slicer_io.export_volume(reference, root / "full.nii")
    image = sitk.ReadImage(str(full))
    np.testing.assert_array_equal(sitk.GetArrayFromImage(image), data)
    np.testing.assert_allclose(image.GetOrigin(), (30, -12, -18), atol=1e-5)

    # IJK [4:18, 3:15, 2:10] in physical RAS, with edges between voxel centers.
    roi = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsROINode")
    roi.SetCenter(-14.25, 29, -1.5)
    roi.SetSize(21, 24, 24)
    cropped = slicer_io.export_volume(reference, root / "crop.nii", roi_node=roi)
    crop = sitk.ReadImage(str(cropped))
    np.testing.assert_array_equal(sitk.GetArrayFromImage(crop), data[2:10, 3:15, 4:18])
    np.testing.assert_allclose(crop.GetOrigin(), (24, -18, -12), atol=1e-5)
    np.testing.assert_allclose(crop.GetSpacing(), (1.5, 2, 3), atol=1e-5)

    codes = {"liver": "10200004", "kidney_left": "64033007", "aorta": "15825003"}
    metadata = [{"value": i, "name": name} for i, name in enumerate(codes, 1)]
    job = client.JobResult(
        {"mask": str(cropped)}, {"mask": {"kind": "label_map", "labels": metadata}}
    )
    labels = client.label_infos(job, "mask")
    target = slicer_io.import_mask(cropped, labels, reference, None, "Anatomy")
    segments = target.GetSegmentation()
    require(segments.GetNumberOfSegments() == 3, "Missing anatomy")
    for value, label in labels.items():
        key = segments.GetSegmentIdBySegmentName(label.name)
        segment = segments.GetSegment(key)
        actual = slicer.util.arrayFromSegmentBinaryLabelmap(target, key, reference)
        np.testing.assert_array_equal(actual != 0, data == value)
        # MRML color tables quantize RGB components to bytes.
        np.testing.assert_allclose(segment.GetColor(), label.color, atol=1 / 255)
        tag = vtk.mutable("")
        require(segment.GetTag("TerminologyEntry", tag), f"Missing terminology for {label.name}")
        require(f"SCT^{codes[label.name]}^" in str(tag), f"Wrong terminology {tag}")
        if label.name == "kidney_left":
            require("SCT^7771000^" in str(tag), "Missing left laterality")

    keep = segments.AddEmptySegment("keep", "Manual annotation")
    original = set(slicer_io.segment_names(target))
    slicer_io.import_mask(cropped, labels, reference, target, "Anatomy")
    appended = set(slicer_io.segment_names(target))
    require(original < appended and len(appended) == 7, "Append lost or duplicated segments")
    slicer_io.import_mask(cropped, labels, reference, target, "Anatomy", replace_existing=True)
    current = slicer_io.segment_names(target)
    require(set(current) & appended == {keep}, "Replace did not preserve only the manual segment")
    require(sorted(current.values()) == sorted([*codes, "Manual annotation"]), "Bad replacement")


def verify_rgb_and_instances(root):
    import MedMLX
    from MedMLXLib import client, slicer_io

    pixels = np.zeros((1, 24, 40, 3), dtype=np.uint8)
    pixels[:, :12, :, 0] = 255
    pixels[:, 12:, :, 2] = 255
    reference = slicer.util.addVolumeFromArray(pixels, nodeClassName="vtkMRMLVectorVolumeNode")
    reference.SetOrigin(-3.5, 5, 8)
    reference.SetSpacing(0.5, 0.75, 2)
    logic = MedMLX.MedMLXLogic()
    details = client.parse_model_details(
        {
            "id": "sam3",
            "task": "segmentation",
            "parameters": [{"name": "image_path"}],
        }
    )
    request = MedMLX.RunRequest(
        details, details.options[0], {"image_path": reference}, controls={"prompt": "object"}
    )
    prepared = logic.prepareRun(request, server_root=root, restrict_paths=True)
    png = Path(prepared.arguments["image_path"])
    require(png.suffix == ".png" and png.is_relative_to(root), "Wrong SAM 3 staging path")
    np.testing.assert_array_equal(sitk.GetArrayFromImage(sitk.ReadImage(str(png))), pixels[0])
    frames = slicer_io.export_volume(reference, root / "frames", export_2d_format="jpeg_dir")
    jpeg = sitk.ReadImage(str(frames / "00000.jpg"))
    require(jpeg.GetSize() == (40, 24) and jpeg.GetNumberOfComponentsPerPixel() == 3, "Bad JPEG")
    # Overlap makes a merged, single-label representation observably wrong.
    stack = np.zeros((2, 24, 40), dtype=bool)
    stack[0, 1:11, 8:23] = True
    stack[1, 7:18, 14:36] = True
    path = root / "masks.npy"
    np.save(path, stack, allow_pickle=False)
    union = root / "union_mask.png"
    sitk.WriteImage(sitk.GetImageFromArray(stack.any(axis=0).astype(np.uint8) * 255), str(union))
    job = client.JobResult(
        {"mask": str(path), "union_mask": str(union)},
        {"mask": {"kind": "binary_mask"}, "union_mask": {"kind": "binary_mask"}},
    )
    result = logic.importArtifacts(prepared, job)
    require(not result.secondary_segmentations, "Union duplicated individual objects")
    target = result.segmentation
    ids = list(slicer_io.segment_names(target))
    require(len(ids) == 2, "Expected two SAM 3 instances")
    for index, key in enumerate(ids):
        mask = slicer.util.arrayFromSegmentBinaryLabelmap(target, key, reference)
        np.testing.assert_array_equal(mask != 0, stack[index : index + 1])


def verify_tables_and_detections(root):
    from MedMLXLib import client, slicer_io

    path = root / "measurements.csv"
    path.write_text('structure,volume_ml\nliver,1234.5\n"kidney, left",134.00\n', encoding="utf-8")
    node = slicer_io.import_table(path, "Measurements")
    require(node.IsA("vtkMRMLTableNode"), "Missing table node")
    table = node.GetTable()
    require((table.GetNumberOfRows(), table.GetNumberOfColumns()) == (2, 2), "Wrong CSV shape")
    require(table.GetColumnName(1) == "volume_ml", "Missing header")
    require(table.GetValue(1, 0).ToString() == "kidney, left", "Quoted cell changed")
    require(table.GetValue(1, 1).ToString() == "134.00", "Precision changed")

    center, size = (-11.5, 23.25, 8), (7, 6, 5)
    payload = {
        "schema_version": "medmlx.detections.v1",
        "coordinate_space": "image_physical",
        "coordinate_convention": "nifti_ras",
        "units": "mm",
        "box_mode": "cccwhd",
        "classes": {"0": "nodule"},
        "detections": [{"box": [*center, *size], "score": 0.94, "label": 0}],
    }
    path = root / "detections.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    reference = slicer.util.addVolumeFromArray(np.zeros((3, 5, 7), dtype=np.int16))
    before = {n.GetID() for n in slicer.util.getNodesByClass("vtkMRMLMarkupsROINode")}
    points = slicer_io.import_detections(client.parse_detections_file(path), reference, "Nodules")
    require(points.IsA("vtkMRMLMarkupsFiducialNode"), "Missing fiducial")
    require(points.GetNumberOfControlPoints() == 1, "Wrong point count")
    xyz = [0.0] * 3
    points.GetNthControlPointPositionWorld(0, xyz)
    np.testing.assert_allclose(xyz, center, atol=1e-5)
    (roi,) = [
        n for n in slicer.util.getNodesByClass("vtkMRMLMarkupsROINode") if n.GetID() not in before
    ]
    np.testing.assert_allclose(roi.GetCenter(), center, atol=1e-5)
    np.testing.assert_allclose(roi.GetSize(), size, atol=1e-5)
    require("0.94" in points.GetNthControlPointLabel(0), "Missing score")


def verify_displacement(root):
    from MedMLXLib import client, slicer_io

    # ITK writes a vector image as a NIfTI (X, Y, Z, 1, 3) field.
    field = np.zeros((5, 7, 9, 3), dtype=np.float32)
    field[..., 0] = 1.5
    image = sitk.GetImageFromArray(field, isVector=True)
    path = root / "displacement_field.nii.gz"
    sitk.WriteImage(image, str(path))
    reference = slicer.util.addVolumeFromArray(np.zeros(field.shape[:3], dtype=np.int16))
    role = "displacement_field"
    job = client.JobResult({role: str(path)}, {role: {"kind": "transform"}})
    artifacts = client.extract_artifacts(job, "unigradicon")
    result = slicer_io.import_all_artifacts(artifacts, reference, None, "Registration")
    (transform,) = result.transforms
    require(transform.IsA("vtkMRMLGridTransformNode"), transform.GetClassName())
    # uniGradICON writes ITK LPS vectors. Positive L displaces toward negative R.
    moved = transform.GetTransformFromParent().TransformPoint((-4, -3, 2))
    np.testing.assert_allclose(moved, (-5.5, -3, 2), atol=1e-5)


def verify_pet():
    from MedMLXLib import slicer_io

    data = np.zeros((4, 8, 10), dtype=np.float32)
    data[2, 4, 7] = 1200
    volume = slicer.util.addVolumeFromArray(data)
    warning = slicer_io.check_pet_suv(volume, "nnunet-autopet", "image_paths.pet")
    require(warning and "SUV" in warning, "Missing PET units warning")


def verify_session(connection, image_path, point, root):
    from MedMLXLib import client

    session = connection.open_session("nninteractive")
    try:
        key = session.session_id
        connection.session_step(key, "set_image", {"image_path": str(image_path)})
        args = client.nninteractive_point_args(point, True, str(root / "interactive"))
        result = connection.session_step(key, "add_prompt", args)
        connection.session_step(key, "reset")
        _, mask = client.select_mask(result)
        prediction = sitk.ReadImage(mask)
        source = sitk.ImageFileReader()
        source.SetFileName(str(image_path))
        source.ReadImageInformation()
        require(prediction.GetSize() == source.GetSize(), "Wrong mask size")
        np.testing.assert_allclose(prediction.GetOrigin(), source.GetOrigin(), atol=1e-4)
        np.testing.assert_allclose(prediction.GetSpacing(), source.GetSpacing(), atol=1e-5)
        np.testing.assert_allclose(prediction.GetDirection(), source.GetDirection(), atol=1e-5)
        require(np.any(sitk.GetArrayViewFromImage(prediction)), "Empty nnInteractive mask")
    finally:
        connection.close_session(session.session_id)
    passed("live.nninteractive")


def verify_ct(connection, root, args, readiness):
    from MedMLXLib import client, slicer_io
    from MedMLXLib.colors import anatomical_color, fallback_color

    if args.ct_path:
        reference = slicer.util.loadVolume(str(args.ct_path.expanduser()), {"show": False})
    else:
        import SampleData

        reference = SampleData.downloadSample("CTChest")
    require(reference and reference.GetImageData().GetDimensions()[2] > 1, "Expected 3D CT")
    image_path = slicer_io.export_volume(reference, root / "ct.nii")
    key = "totalsegmentator"
    arguments = {"image_path": str(image_path), "output_dir": str(root / "total"), "mode": "fast"}
    check = connection.check_run(key, arguments, timeout=120.0)
    require(
        check.run_ready is True
        or (check.run_ready is None and readiness.weights_source == "download"),
        check.reason or "TotalSegmentator check_run failed",
    )
    passed("live.check_run")
    job = connection.start(key, arguments)
    result = connection.wait(job, threading.Event(), lambda *_: slicer.app.processEvents())
    artifacts = client.extract_artifacts(result, key)
    summary = slicer_io.import_all_artifacts(artifacts, reference, None, "TotalSegmentator")
    target = summary.segmentation
    require(target and summary.segments > 0, "No TotalSegmentator segments imported")
    labels = {label.name: label for label in artifacts.masks[0].labels.values()}
    point = None
    for segment_id, name in slicer_io.segment_names(target).items():
        label = labels.get(name)
        if not label or label.color == fallback_color(label.value):
            continue
        segment = target.GetSegmentation().GetSegment(segment_id)
        np.testing.assert_allclose(
            segment.GetColor(), anatomical_color(name, label.value), atol=1 / 255
        )
        if point is None:
            mask = slicer.util.arrayFromSegmentBinaryLabelmap(target, segment_id, reference)
            indices = np.flatnonzero(mask)
            if indices.size:
                # KJI in MRML arrays, IJK in the NIfTI exported above.
                k, j, i = np.unravel_index(indices[indices.size // 2], mask.shape)
                point = (int(i), int(j), int(k))
    require(point is not None, "No nonempty segment with an anatomical color")
    passed(f"live.totalsegmentator segments={summary.segments}")
    if args.test_interactive:
        verify_session(connection, image_path, point, root)


def verify_live(args):
    from urllib.parse import urlsplit

    from MedMLXLib import client, install, server

    home = install.default_home()
    local = server.LocalServer(home)
    try:
        if args.endpoint:
            endpoint = client.normalize_mcp_url(args.endpoint)
            require(
                urlsplit(endpoint).hostname in {"127.0.0.1", "localhost", "::1"},
                "Use a loopback endpoint for local files and the MedMLX bearer token",
            )
        else:
            local.connect_or_start(install.find_medmlx(home), threading.Event())
            endpoint = local.endpoint
        connection = client.McpHttpClient(endpoint)
        require(connection.ping(timeout=10), "Endpoint did not identify itself as MedMLX")
        runtime = connection.runtime_info()
        require(
            runtime.version and install.is_compatible_version(runtime.version),
            f"Incompatible MedMLX version {runtime.version}",
        )
        require(runtime.mlx_usable, "MLX unavailable")
        catalog = connection.list_models(task=None)
        ids = ["totalsegmentator", "nninteractive"]
        require(set(ids) <= {row.id for row in catalog}, "Missing required model")
        readiness = connection.model_readiness(ids)
        for key in ids:
            require(key in readiness, f"No readiness result for {key}")
            if key == "totalsegmentator" or args.test_interactive:
                require(readiness[key].runtime_ready, readiness[key].reason or key)
        passed(f"live.catalog version={runtime.version} models={len(catalog)}")
        require(runtime.root or not runtime.restrict_paths, "Restricted server did not report root")
        parent = server.staging_parent(
            Path(tempfile.gettempdir()), Path(runtime.root), runtime.restrict_paths
        )
        with tempfile.TemporaryDirectory(dir=parent, prefix="medmlx-verify-") as scratch:
            verify_ct(connection, Path(scratch), args, readiness["totalsegmentator"])
    finally:
        if local.owned:
            local.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--endpoint")
    parser.add_argument("--ct-path", type=Path)
    parser.add_argument("--test-interactive", action="store_true")
    args = parser.parse_args()
    if not args.live and (args.endpoint or args.ct_path or args.test_interactive):
        parser.error("--endpoint, --ct-path and --test-interactive require --live")

    failed = False
    with tempfile.TemporaryDirectory(prefix="medmlx-offline-") as scratch:
        root = Path(scratch)
        checks = [
            ("offline.module", verify_module),
            ("offline.effect", verify_effect),
            ("offline.geometry", lambda: verify_geometry(root)),
            ("offline.rgb_and_instances", lambda: verify_rgb_and_instances(root)),
            ("offline.tables_and_detections", lambda: verify_tables_and_detections(root)),
            ("offline.displacement", lambda: verify_displacement(root)),
            ("offline.pet", verify_pet),
        ]
        for name, check in checks:
            try:
                check()
                passed(name)
            except Exception as error:
                failed = True
                print(f"FAIL {name} {error}", flush=True)
                traceback.print_exc()
    if failed:
        return 1
    if args.live:
        verify_live(args)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print(f"FAIL verification {error}", flush=True)
        traceback.print_exc()
        sys.exit(1)
