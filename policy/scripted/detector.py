"""Optional offline YOLO segmentation + keypoint perception (base frame, metres).

Call ``detect(rgb, joint_pos)`` for a WRIST image. None means unavailable/broken and
requests the existing perception fallback. [] means the model saw no parts.
``/weights/detector.pt`` is our ZIP bundle, not a standalone Ultralytics checkpoint.
No imports of torch/ultralytics and no filesystem writes until a bundle is present.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import tempfile
import threading
import zipfile

import cv2
import numpy as np

from . import geom

WEIGHTS = Path("/weights/detector.pt")
TABLE_Z = -0.187
_BACKEND = None
_FAILED = None
_LOCK = threading.Lock()


def _iou(a, b):
    lo = np.maximum(a[:2], b[:2])
    hi = np.minimum(a[2:], b[2:])
    inter = float(np.maximum(hi - lo, 0).prod())
    union = float(np.maximum(a[2:] - a[:2], 0).prod() + np.maximum(b[2:] - b[:2], 0).prod()) - inter
    return inter / max(union, 1e-9)


def _direction(v):
    return float(math.atan2(v[1], v[0]))


def _bolt_centre(T, f, uv, part, pose):
    """Fit endpoint rays to the known cylinder dimensions and tabletop support.

    A small elevation search avoids treating the tip of an upright bolt as a table
    pixel. It is a geometric estimate, not force/contact sensing.
    """
    length, hh = part["length"], part["head_height"]
    rh, rs = part["across_flats"] / 2, part["diameter"] / 2
    hx, tx = length / 2, -(length + hh) / 2
    if pose == "standing":
        elevations = np.linspace(-1, -.966, 33)  # standing on the head, as generated
    elif pose == "leaning":
        elevations = np.r_[np.linspace(-.966, -.259, 49), np.linspace(.259, .966, 49)]
    else:
        elevations = np.linspace(-.259, .259, 65)
    radial = np.sqrt(np.maximum(0, 1 - elevations**2))
    bottom = np.minimum(hx * elevations - abs(elevations) * hh / 2 - rh * radial,
                        -hh / 2 * elevations - abs(elevations) * length / 2 - rs * radial)
    z = TABLE_Z - bottom
    head = geom.to_plane(T, f, np.repeat(uv[:1], len(z), axis=0), z + hx * elevations)
    tip = geom.to_plane(T, f, np.repeat(uv[1:2], len(z), axis=0), z + tx * elevations)
    delta = head - tip
    errors = abs(np.linalg.norm(delta, axis=1) - (hx - tx))
    # Weak prior breaks nearly frontal/vertical ambiguities without imposing head yaw.
    errors += 1e-5 * abs(elevations)
    k = int(np.argmin(errors))
    centre = head[k] - hx * delta[k] / (hx - tx)
    return centre, delta[k], float(z[k])


def _decode_instance(mask, points, kind, pose, part, T, f, confidence):
    ys, xs = np.where(mask)
    if len(xs) < 3:
        return None
    if points.shape != (2, 3) or not np.isfinite(points).all():
        raise ValueError("Invalid keypoint output")
    if points[0, 2] < .25 or (kind.startswith(("bolt", "nut")) and points[1, 2] < .25):
        return None
    uv = np.array([xs.mean(), ys.mean()])
    if kind.startswith("bolt"):
        centre, direction, z = _bolt_centre(T, f, points[:, :2], part, pose)
        head_yaw = _direction(direction)
    else:
        z = TABLE_Z + (part["thickness"] / 2 if pose == "lying" else part.get("across_flats", part.get("outer_diameter", .04)) / 2)
        centre = geom.to_plane(T, f, points[:1, :2], z)[0]
        head_yaw = 0.0
    # A visible footprint at the estimated surface plane supplies existing geometric fields.
    sample = np.column_stack([xs, ys])[::max(1, len(xs) // 1024)]
    footprint = geom.to_plane(T, f, sample, z)[:, :2]
    if not np.isfinite(footprint).all() or not np.isfinite(centre).all():
        raise ValueError("Nonfinite projection")
    cov = np.cov(footprint.T)
    _, axes = np.linalg.eigh(cov)
    principal = axes[:, 1]
    projected = footprint @ axes
    axis_yaw = _direction(principal)
    flat_yaw = 0.0
    if kind.startswith("nut"):
        flat = geom.to_plane(T, f, points[:, :2], z)
        flat_yaw = (_direction(flat[1] - flat[0]) + math.pi / 6) % (math.pi / 3) - math.pi / 6
    # Exterior YOLO polygons fill ring holes. Use the known size's geometric hole fraction,
    # rather than pretending the filled segmentation learned an interior contour.
    hole = 0.0
    if pose == "lying" and kind.startswith("washer"):
        hole = (part["inner_diameter"] / part["outer_diameter"]) ** 2
    elif pose == "lying" and kind.startswith("nut"):
        hole = math.pi * (part["hole"] / 2) ** 2 / (math.sqrt(3) / 2 * part["across_flats"] ** 2)
    return {"xy": centre[:2].tolist(), "axis_yaw": axis_yaw, "head_yaw": head_yaw, "flat_yaw": float(flat_yaw),
            "length": float(np.ptp(projected[:, 1])), "width": float(np.ptp(projected[:, 0])),
            "hole": float(hole), "pixels": int(len(xs)), "uv": uv.tolist(), "kind": kind, "pose": pose,
            "cut": bool(xs.min() <= 1 or ys.min() <= 1 or xs.max() >= 638 or ys.max() >= 358),
            "confidence": float(confidence)}


class Detector:
    def __init__(self, weights=WEIGHTS, threads=2):
        self._temp = tempfile.TemporaryDirectory(prefix="dt-detector-")
        self.error = None
        with zipfile.ZipFile(weights) as bundle:
            self.meta = json.loads(bundle.read("metadata.json"))
            if self.meta.get("format") != "digital-twin-detector-v1":
                raise ValueError("Not a Digital Twin detector bundle")
            backend = self.meta.get("backend", "pytorch")
            ext = "onnx" if backend == "onnx" else "pt"
            names = [f"segment.{ext}", f"pose.{ext}"]
            paths = []
            for name in names:
                info = bundle.getinfo(name)
                if info.file_size > 100 * 1024 * 1024:
                    raise ValueError("Unexpectedly large nano checkpoint")
                data = bundle.read(name)
                if hashlib.sha256(data).hexdigest() != self.meta["sha256"][name]:
                    raise ValueError(f"Corrupt {name}")
                path = Path(self._temp.name) / name
                path.write_bytes(data)
                paths.append(path)
        self.backend = backend
        if backend == "onnx":
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            self.segment = ort.InferenceSession(str(paths[0]), options, providers=["CPUExecutionProvider"])
            self.pose = ort.InferenceSession(str(paths[1]), options, providers=["CPUExecutionProvider"])
        else:
            import torch
            from ultralytics import YOLO
            torch.set_num_threads(threads)
            self.segment = YOLO(str(paths[0]), task="segment")
            self.pose = YOLO(str(paths[1]), task="pose")
        self.options = dict(device="cpu", imgsz=self.meta.get("imgsz", [384, 640]), verbose=False,
                            conf=self.meta.get("confidence", .25), iou=.55, max_det=32, rect=True)
        self.catalogue = self.meta["catalogue"]
        if not self.catalogue:
            raise ValueError("Empty catalogue")
        self.seg_names = {int(k): v for k, v in self.meta["seg_names"].items()}
        self.pose_names = {int(k): v for k, v in self.meta["pose_names"].items()}

    def _onnx_predictions(self, rgb):
        """YOLO11's exported raw tensors; fixed RGB letterbox and class-aware NMS.

        Direct ORT avoids importing torch/Ultralytics in the judging process and
        explicitly limits both runtime thread pools on a busy CPU.
        """
        h, w = self.options["imgsz"]
        scale = min(w / 640, h / 360)
        rw, rh = round(640 * scale), round(360 * scale)
        left, top = (w - rw) // 2, (h - rh) // 2
        canvas = np.full((h, w, 3), 114, np.uint8)
        canvas[top:top + rh, left:left + rw] = cv2.resize(rgb, (rw, rh))
        tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / 255
        segmentation = self.segment.run(None, {self.segment.get_inputs()[0].name: tensor})
        poses = self.pose.run(None, {self.pose.get_inputs()[0].name: tensor})

        def select(raw, nc):
            rows = raw[0].T
            classes = rows[:, 4:4 + nc].argmax(1)
            scores = rows[np.arange(len(rows)), classes + 4]
            keep = scores >= self.options["conf"]
            rows, classes, scores = rows[keep], classes[keep], scores[keep]
            xywh = rows[:, :4].copy()
            xywh[:, :2] -= xywh[:, 2:] / 2
            # Class offsets make OpenCV's scalar NMS equivalent to class-aware NMS.
            shifted = xywh.copy()
            shifted[:, :2] += classes[:, None] * 4096
            ids = cv2.dnn.NMSBoxes(shifted.tolist(), scores.tolist(), self.options["conf"], self.options["iou"])
            ids = np.asarray(ids, dtype=int).reshape(-1)[:self.options["max_det"]]
            boxes = xywh[ids].copy()
            boxes[:, 2:] += boxes[:, :2]
            boxes = (boxes - [left, top, left, top]) / scale
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, 640)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, 360)
            return np.column_stack([boxes, scores[ids], classes[ids]]), rows[ids, 4 + nc:]

        sb, coeff = select(segmentation[0], len(self.seg_names))
        pb, points = select(poses[0], len(self.pose_names))
        points = points.reshape(-1, 2, 3)
        points[:, :, :2] = (points[:, :, :2] - [left, top]) / scale
        proto = segmentation[1][0]
        if len(sb):
            logits = (coeff @ proto.reshape(proto.shape[0], -1)).reshape(-1, *proto.shape[1:])
        else:
            logits = np.empty((0, *proto.shape[1:]))
        masks = []
        for box, logit in zip(sb, logits):
            large = cv2.resize(logit, (w, h), interpolation=cv2.INTER_LINEAR)[top:top + rh, left:left + rw]
            mask = cv2.resize(large, (640, 360), interpolation=cv2.INTER_LINEAR) > 0
            x1, y1, x2, y2 = box[:4]
            yy, xx = np.ogrid[:360, :640]
            masks.append(mask & (xx >= x1) & (xx < x2) & (yy >= y1) & (yy < y2))
        return sb, pb, masks, points

    def predict(self, rgb, joint_pos, camera_to_base=None, focal=None):
        if np.asarray(rgb).shape != (360, 640, 3) or np.asarray(rgb).dtype != np.uint8:
            raise ValueError("Expected 640x360 uint8 RGB wrist image")
        q = np.asarray(joint_pos, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError("Expected six finite joints")
        T = geom.wrist_camera(q) if camera_to_base is None else np.asarray(camera_to_base, dtype=float)
        f = geom.focal("wrist") if focal is None else float(focal)
        if self.backend == "onnx":
            sb, pb, masks, points = self._onnx_predictions(rgb)
        else:
            # Ultralytics numpy inputs are BGR; real policy observations are RGB.
            bgr = np.ascontiguousarray(rgb[..., ::-1])
            seg = self.segment.predict(bgr, **self.options, retina_masks=True)[0]
            pose = self.pose.predict(bgr, **self.options)[0]
            if not len(seg.boxes) and not len(pose.boxes):
                return []
            if seg.masks is None or pose.keypoints is None:
                raise ValueError("Segmentation/keypoint models disagree or bundle is incomplete")
            sb, pb = seg.boxes.data.cpu().numpy(), pose.boxes.data.cpu().numpy()
            masks, points = seg.masks.data.cpu().numpy(), pose.keypoints.data.cpu().numpy()
        if not len(sb) and not len(pb):
            return []
        if not len(sb) or not len(pb):
            raise ValueError("Segmentation/keypoint models disagree")
        # Global one-to-one assignment prevents pairing two touching parts with the same pose.
        from scipy.optimize import linear_sum_assignment
        cost = np.ones((len(sb), len(pb))) * 10
        for i, a in enumerate(sb):
            kind = self.seg_names[int(a[5])]
            if kind not in self.catalogue:
                raise ValueError(f"Unknown class {kind}")
            for j, b in enumerate(pb):
                label = self.pose_names[int(b[5])]
                if label.rsplit("__", 1)[0] == kind:
                    cost[i, j] = 1 - _iou(a[:4], b[:4])
        ii, jj = linear_sum_assignment(cost)
        pairs = [(i, j) for i, j in zip(ii, jj) if cost[i, j] <= .8]
        if len(pairs) != len(sb):
            # Partial confident lists can silently omit the requested target: request fallback.
            raise ValueError("Could not pair every segmentation with same-kind keypoints")
        out = []
        for i, j in pairs:
            kind, state = self.pose_names[int(pb[j, 5])].rsplit("__", 1)
            if state not in {"lying", "standing", "leaning"}:
                raise ValueError(f"Unknown posture {state}")
            mask = masks[i] > .5
            if mask.shape != (360, 640):
                mask = cv2.resize(mask.astype(np.uint8), (640, 360), interpolation=cv2.INTER_NEAREST).astype(bool)
            result = _decode_instance(mask, points[j], kind, state, self.catalogue[kind], T, f, min(sb[i, 4], pb[j, 4]))
            if result is None:
                raise ValueError("Uncertain keypoints; use fallback")
            out.append(result)
        return out


def detect(rgb, joint_pos):
    """Return legacy perception dictionaries plus exact-size ``kind`` and ``pose``.

    Missing/corrupt/incompatible weights or inference failure return None. Failure
    to load is cached until the bundle changes; frame-specific failures are retried.
    An empty successful result stays [], so callers must test ``is None``.
    """
    global _BACKEND, _FAILED
    with _LOCK:
        try:
            path = Path(WEIGHTS)
            if not path.is_file():
                return None
            signature = (str(path), path.stat().st_mtime_ns, path.stat().st_size)
            if _FAILED == signature:
                return None
            if _BACKEND is None or _BACKEND[0] != signature:
                try:
                    _BACKEND = (signature, Detector(path))
                    _FAILED = None
                except Exception:
                    _FAILED = signature
                    return None
            return _BACKEND[1].predict(rgb, joint_pos)
        except Exception:
            return None
