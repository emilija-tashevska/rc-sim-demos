"""Held-out, one-to-one perception comparison. Never substitutes fallback into YOLO metrics.

python training/detector/eval.py --data /tmp/detector-data --weights /tmp/detector.pt --out /tmp/detector-eval
Use --baseline-only before training. Test seeds are checked against the entire manifest.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import platform
import sys
import time

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

# Modal may import this entrypoint as /root/<name>.py instead of its repository path.
_SOURCE = Path(__file__).resolve()
REPO = (_SOURCE.parents[2] if len(_SOURCE.parents) > 2
        and (_SOURCE.parents[2] / "policy").is_dir() else Path("/repo"))
sys.path.insert(0, str(REPO))


def angle_error(a, b, period=2 * math.pi):
    return abs((float(a) - float(b) + period / 2) % period - period / 2)


def match(truth, detections, gate=.05):
    """Maximize valid match count, then minimize distance; no many-to-one matches."""
    if not truth or not detections:
        return []
    a = np.asarray([p["xy"] for p in truth])
    b = np.asarray([p["xy"] for p in detections])
    distances = np.linalg.norm(a[:, None] - b[None], axis=2)
    cost = np.where(distances <= gate, distances, 1e6)
    ii, jj = linear_sum_assignment(cost)
    return [(int(i), int(j), float(distances[i, j])) for i, j in zip(ii, jj) if distances[i, j] <= gate]


def new_bucket():
    return dict(images=0, truth=0, matched=0, missed=0, false=0, failures=0,
                position_mm=[], kind_correct=[], head_correct=[], nut_yaw_deg=[], latency_ms=[])


def accumulate(bucket, truth, detections, latency, failure=False):
    pairs = match(truth, detections)
    bucket["images"] += 1
    bucket["truth"] += len(truth)
    bucket["matched"] += len(pairs)
    bucket["missed"] += len(truth) - len(pairs)
    bucket["false"] += len(detections) - len(pairs)
    bucket["failures"] += int(failure)
    bucket["latency_ms"].append(latency)
    for i, j, distance in pairs:
        t, d = truth[i], detections[j]
        bucket["position_mm"].append(distance * 1000)
        if "kind" in d:
            bucket["kind_correct"].append(d["kind"] == t["kind"])
        if t["kind"].startswith("bolt") and t["pose"] != "standing" and np.linalg.norm(np.asarray(t["R"])[:2, 0]) > .25:
            # Direction, rather than arbitrary vertical bolt azimuth: correct half-plane.
            bucket["head_correct"].append(angle_error(d["head_yaw"], t["head_yaw"]) < math.pi / 2)
        if t["kind"].startswith("nut") and t["pose"] == "lying":
            bucket["nut_yaw_deg"].append(math.degrees(angle_error(d["flat_yaw"], t["flat_yaw"], math.pi / 3)))


def summarize(bucket):
    result = {k: v for k, v in bucket.items() if not isinstance(v, list)}
    def statistic(name, function):
        return float(function(bucket[name])) if bucket[name] else None
    result.update(position_median_mm=statistic("position_mm", np.median),
                  position_p95_mm=statistic("position_mm", lambda x: np.percentile(x, 95)),
                  kind_accuracy=statistic("kind_correct", np.mean), kind_n=len(bucket["kind_correct"]),
                  head_accuracy=statistic("head_correct", np.mean), head_n=len(bucket["head_correct"]),
                  nut_yaw_mae_deg=statistic("nut_yaw_deg", np.mean), nut_n=len(bucket["nut_yaw_deg"]),
                  latency_median_ms=statistic("latency_ms", np.median),
                  latency_p95_ms=statistic("latency_ms", lambda x: np.percentile(x, 95)))
    return result


def table(rows):
    lines = ["| Method | Room | View | Images | Matched / GT | XY median / p95 mm | Kind accuracy | Head direction | Nut yaw MAE ° | Missed | False | Failed images | CPU p95 ms |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def n(x):
        return "—" if x is None else f"{x:.2f}"
    def pct(x, count):
        return "—" if x is None else f"{100*x:.1f}% (n={count})"
    for r in rows:
        lines.append(f"| {r['method']} | {r['room']} | {r['view']} | {r['images']} | {r['matched']} / {r['truth']} | "
                     f"{n(r['position_median_mm'])} / {n(r['position_p95_mm'])} | {pct(r['kind_accuracy'], r['kind_n'])} | "
                     f"{pct(r['head_accuracy'], r['head_n'])} | {n(r['nut_yaw_mae_deg'])} (n={r['nut_n']}) | "
                     f"{r['missed']} | {r['false']} | {r['failures']} | {n(r['latency_p95_ms'])} |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--weights", type=Path, default=Path("/weights/detector.pt"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", choices=("test", "val"), default="test")
    ap.add_argument("--baseline-only", action="store_true")
    ap.add_argument("--include-sides", action="store_true", help="Learned detector with recorded true side-camera calibration; no baseline")
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--latency-limit-ms", type=float, default=100)
    args = ap.parse_args(argv)
    cv2.setNumThreads(2)
    from policy.scripted import perception
    from policy.scripted.detector import Detector
    records = [json.loads(line) for line in (args.data / "manifest.jsonl").read_text().splitlines()]
    seeds = {}
    for row in records:
        if seeds.setdefault(row["seed"], row["split"]) != row["split"]:
            raise ValueError(f"Seed leakage: {row['seed']}")
    selected = [r for r in records if r["split"] == args.split and (r["camera"] == "wrist" or args.include_sides)]
    if args.max_images:
        selected = selected[:args.max_images]
    if not selected:
        raise ValueError(f"No {args.split} images; generate more seeds")
    start = time.perf_counter()
    detector = None if args.baseline_only else Detector(args.weights)
    load_ms = 1000 * (time.perf_counter() - start) if detector else None
    # Separate cold start / warmup from steady-state inference (JPEG decode excluded).
    warmup_ms = None
    if detector:
        row = selected[0]
        t = json.loads((args.data / row["truth"]).read_text())
        rgb = np.asarray(Image.open(args.data / row["image"]).convert("RGB"))
        start = time.perf_counter()
        for _ in range(3):
            try:
                detector.predict(rgb, t["joint_pos"])
            except ValueError:
                pass  # An unpaired detection is scored as a failed frame below.
        warmup_ms = (time.perf_counter() - start) * 1000
    buckets, frames = defaultdict(new_bucket), []
    for index, row in enumerate(selected):
        t = json.loads((args.data / row["truth"]).read_text())
        rgb = np.asarray(Image.open(args.data / row["image"]).convert("RGB"))
        view = "survey" if row["view"] == "survey" else "closeup" if row["camera"] == "wrist" else f"{row['camera']}/true-camera"
        methods = ["YOLO"] if detector else []
        if row["camera"] == "wrist":
            methods.insert(0, "scripted")
        for method in methods:
            error = None
            start = time.perf_counter()
            try:
                if method == "scripted":
                    detections = perception.detect_parts(rgb, t["joint_pos"])
                elif row["camera"] == "wrist":
                    detections = detector.predict(rgb, t["joint_pos"])
                else:
                    detections = detector.predict(rgb, t["joint_pos"], t["camera_to_base"], t["focal"])
            except Exception as exc:
                detections, error = [], f"{type(exc).__name__}: {exc}"
            latency = 1000 * (time.perf_counter() - start)
            key = (method, row["room"], view)
            accumulate(buckets[key], t["objects"], detections, latency, failure=error is not None)
            frames.append(dict(image=row["image"], method=method, latency_ms=latency, error=error, detections=detections))
        if index % 50 == 0:
            print(f"evaluated {index + 1}/{len(selected)} images", flush=True)
    rows = [dict(method=k[0], room=k[1], view=k[2], **summarize(v)) for k, v in sorted(buckets.items())]
    learned_times = [f["latency_ms"] for f in frames if f["method"] == "YOLO"]
    p95 = float(np.percentile(learned_times, 95)) if learned_times else None
    meta = dict(split=args.split, seeds=sorted({r['seed'] for r in selected}), images=len(selected),
                machine=platform.platform(), processor=platform.processor(), opencv_threads=cv2.getNumThreads(),
                onnx_intra_op_threads=2 if detector else None,
                weights=str(args.weights) if detector else None, load_ms=load_ms, warmup_three_images_ms=warmup_ms,
                latency_p95_ms=p95, latency_limit_ms=args.latency_limit_ms,
                latency_pass=p95 <= args.latency_limit_ms if p95 is not None else None)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(dict(metadata=meta, rows=rows), indent=2))
    (args.out / "frames.jsonl").write_text("".join(json.dumps(f) + "\n" for f in frames))
    notes = ("\n\nOne-to-one matching within 50 mm of the true body origin; position/orientation/class metrics use matched detections. "
             "Missed and false counts are reported separately, so accuracy cannot conceal recall. Kind means exact size class; "
             "the scripted baseline has no kind output (—). Head direction is correct within 90° for nonvertical bolts. "
             "Nut yaw MAE is modulo 60°, evaluated only for flat nuts. Failed YOLO frames count all visible truth objects as missed; "
             "no scripted fallback is included in YOLO results. Survey and close-up results are separate because the baseline's "
             "robot mask is survey-specific. Side views, when requested, use recorded true calibration and have no scripted comparison. "
             "CPU latency excludes JPEG loading and three warm-ups; includes both networks, association and projection.\n")
    if detector is None:
        notes += "\nYOLO measurements pending training; --baseline-only does not fabricate detector results.\n"
    report = table(rows) + notes + "\n```json\n" + json.dumps(meta, indent=2) + "\n```\n"
    (args.out / "results.md").write_text(report)
    print(report)
    if p95 is not None and p95 > args.latency_limit_ms:
        raise SystemExit(f"CPU p95 {p95:.1f} ms exceeds {args.latency_limit_ms:g} ms; results saved, deployment gate failed")


if __name__ == "__main__":
    main()
