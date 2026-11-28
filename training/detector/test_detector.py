"""Small contract/geometry tests; rendering and trained accuracy are separate integration checks."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import zipfile

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from policy.scripted import detector, geom
from training.detector.make_data import SURVEY_Q, polygon, posture, split_for_seed
from training.detector.eval import angle_error, match, accumulate, new_bucket, summarize


def test_split_is_seed_only_and_has_all_splits():
    assignments = {s: split_for_seed(s) for s in range(250)}
    assert set(assignments.values()) == {"train", "val", "test"}
    for s, split in assignments.items():
        assert split_for_seed(s) == split


def test_polygon_keeps_occlusion_gaps_and_disconnected_islands():
    mask = np.zeros((90, 160), np.uint8)
    mask[10:30, 10:30] = 1
    mask[45:60, 80:100] = 1
    mask[18:23, 18:23] = 0
    p = polygon(mask)
    rendered = np.zeros_like(mask)
    cv2.fillPoly(rendered, [p.astype(np.int32)], 1)
    assert (rendered[mask == 1] == 1).all()
    assert rendered[35, 55] == 0  # no convex-hull fill across occluders
    assert rendered.sum() < mask.sum() + 120  # holes and one-pixel bridges only


def test_posture_uses_actual_body_axes():
    assert posture("bolt_m16x50", np.eye(3)) == "lying"
    assert posture("nut_m12", np.eye(3)) == "lying"
    R = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
    assert posture("bolt_m16x50", R) == "standing"
    assert posture("nut_m12", R) == "standing"


def test_global_match_never_reuses_a_detection():
    truth = [{"xy": [0, 0]}, {"xy": [.01, 0]}]
    assert len(match(truth, [{"xy": [.004, 0]}])) == 1
    pairs = match(truth, [{"xy": [.005, 0]}, {"xy": [.061, 0]}])
    assert len(pairs) == 1
    assert match(truth, [{"xy": [1, 1]}]) == []


def test_symmetry_and_direction():
    assert angle_error(.1, .1 + math.pi / 3, math.pi / 3) < 1e-12
    assert angle_error(0, math.pi) == math.pi


@pytest.mark.parametrize("elevation,state", [(0., "lying"), (-.6, "leaning"), (-1., "standing")])
def test_bolt_ray_fit_recovers_base_centre(elevation, state):
    p = {"length": .07, "head_height": .015, "diameter": .024, "across_flats": .036}
    hx, tx = .035, -.0425
    radial = math.sqrt(1 - elevation**2)
    bottom = min(hx * elevation - abs(elevation) * .0075 - .018 * radial,
                 -.0075 * elevation - abs(elevation) * .035 - .012 * radial)
    centre = np.array([.73, -.23, detector.TABLE_Z - bottom])
    u = np.array([radial * math.cos(.7), radial * math.sin(.7), elevation])
    truth = np.stack([centre + hx * u, centre + tx * u])
    T, f = geom.wrist_camera(SURVEY_Q), geom.focal("wrist")
    uv, depth = geom.project(T, f, truth)
    actual, direction, z = detector._bolt_centre(T, f, uv, p, state)
    assert (depth > 0).all()
    assert np.linalg.norm(actual - centre) < .003
    if state != "standing":
        assert direction @ u > 0


def test_ring_center_and_required_fields():
    T, f = geom.wrist_camera(SURVEY_Q), geom.focal("wrist")
    centre = np.array([.75, -.1, detector.TABLE_Z + .01])
    uv, _ = geom.project(T, f, [centre, centre + [.015, 0, 0]])
    mask = np.zeros((360, 640), np.uint8)
    cv2.circle(mask, tuple(uv[0].astype(int)), 10, 1, -1)
    points = np.column_stack([uv, np.ones(2)])
    result = detector._decode_instance(mask, points, "nut_m20", "lying", {"thickness": .02, "across_flats": .03, "hole": .02}, T, f, .9)
    assert set(("xy", "axis_yaw", "head_yaw", "flat_yaw", "length", "width", "hole", "pixels", "uv", "kind", "pose", "cut")) <= result.keys()
    assert np.linalg.norm(np.asarray(result["xy"]) - centre[:2]) < 1e-8
    assert abs(result["flat_yaw"]) < 1e-8
    assert 0 < result["hole"] < 1


def test_missing_and_broken_weights_return_none(tmp_path, monkeypatch):
    path = tmp_path / "detector.pt"
    monkeypatch.setattr(detector, "WEIGHTS", path)
    monkeypatch.setattr(detector, "_BACKEND", None)
    monkeypatch.setattr(detector, "_FAILED", None)
    rgb = np.zeros((360, 640, 3), np.uint8)
    assert detector.detect(rgb, SURVEY_Q) is None
    path.write_bytes(b"broken")
    assert detector.detect(rgb, SURVEY_Q) is None
    assert detector.detect(rgb, SURVEY_Q) is None
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("metadata.json", json.dumps({"format": "wrong"}))
    assert detector.detect(rgb, SURVEY_Q) is None


def test_successful_empty_is_not_unavailable(tmp_path, monkeypatch):
    path = tmp_path / "detector.pt"
    path.write_bytes(b"mock")
    class Empty:
        def __init__(self, weights):
            pass
        def predict(self, rgb, q):
            return []
    monkeypatch.setattr(detector, "WEIGHTS", path)
    monkeypatch.setattr(detector, "Detector", Empty)
    monkeypatch.setattr(detector, "_BACKEND", None)
    monkeypatch.setattr(detector, "_FAILED", None)
    assert detector.detect(np.zeros((360, 640, 3), np.uint8), SURVEY_Q) == []


def test_failed_detector_is_not_counted_as_fallback_success():
    b = new_bucket()
    accumulate(b, [{"xy": [0, 0]}], [], 20, failure=True)
    r = summarize(b)
    assert r["missed"] == 1 and r["failures"] == 1 and r["matched"] == 0
    assert r["kind_accuracy"] is None


def test_onnx_letterbox_masks_keypoints_and_nms():
    class Session:
        def __init__(self, output):
            self.output = output
        def get_inputs(self):
            from types import SimpleNamespace
            return [SimpleNamespace(name="images")]
        def run(self, names, inputs):
            tensor = inputs["images"]
            assert tensor.shape == (1, 3, 384, 640)
            assert abs(tensor[0, 0, 0, 0] - 114 / 255) < 1e-6
            assert tensor[0, 0, 12, 0] == 1  # RGB remains RGB, never swapped for ORT
            return self.output
    d = detector.Detector.__new__(detector.Detector)
    d.options = {"imgsz": [384, 640], "conf": .25, "iou": .55, "max_det": 32}
    d.seg_names, d.pose_names = {0: "bolt_m16x50"}, {0: "bolt_m16x50__lying"}
    raw = np.zeros((1, 4 + 1 + 32, 2), np.float32)
    raw[0, :5, 0] = [320, 192, 40, 20, .9]
    raw[0, :5, 1] = [321, 192, 40, 20, .8]  # same-class duplicate must be suppressed
    raw[0, 5:, :] = 1
    pose = np.zeros((1, 4 + 1 + 6, 1), np.float32)
    pose[0, :, 0] = [320, 192, 40, 20, .9, 330, 192, .9, 310, 192, .9]
    d.segment = Session([raw, np.ones((1, 32, 96, 160), np.float32)])
    d.pose = Session([pose])
    rgb = np.zeros((360, 640, 3), np.uint8)
    rgb[..., 0] = 255
    sb, pb, masks, kpts = d._onnx_predictions(rgb)
    assert len(sb) == len(pb) == len(masks) == len(kpts) == 1
    assert np.allclose(sb[0, :4], [300, 170, 340, 190])
    assert masks[0].sum() == 800
    assert np.allclose(kpts[0, :, :2], [[330, 180], [310, 180]])


def test_dataset_label_paths_remain_separate_after_loading(tmp_path):
    """Exercise the installed Ultralytics 8.4.216 verifier, including our symlink layout."""
    from PIL import Image
    from ultralytics.data.utils import img2label_paths, verify_image_label
    image_root = tmp_path / "images/train"
    image_root.mkdir(parents=True)
    Image.fromarray(np.zeros((360, 640, 3), np.uint8)).save(image_root / "example.jpg", quality=90)
    for task in ("seg", "pose"):
        parent = tmp_path / task / "images"
        parent.mkdir(parents=True)
        (parent / "train").symlink_to("../../images/train", target_is_directory=True)
        labels = tmp_path / task / "labels/train"
        labels.mkdir(parents=True)
        line = "0 .1 .1 .2 .1 .2 .2 .1 .2" if task == "seg" else "0 .15 .15 .1 .1 .14 .15 1 .16 .15 1"
        label = labels / "example.txt"
        label.write_text(line + "\n")
        image = str(parent / "train/example.jpg")
        assert Path(img2label_paths([image])[0]) == label
        result = verify_image_label((image, str(label), "", task == "pose", 39, 2 if task == "pose" else 0, 3, False))
        assert result[8] == 0, result[9]
        assert len(result[1]) == 1
