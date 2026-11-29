"""Evaluate cached JPEGs against simulator truth; no renderer needed.

python training/seat_refine/eval.py --data /tmp/seat-data --out /tmp/seat-results
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from policy.scripted import geom, seat_refine


def evaluate(data, out):
    out.mkdir(parents=True, exist_ok=True)
    records = json.loads((data / "manifest.json").read_text())
    rows, previews = [], []
    for record in records:
        rgb = np.asarray(Image.open(data / record["image"]).convert("RGB"))
        prior = seat_refine._prior(geom.G()["seats_in_fixture_frame"][record["seat"]], record["prior"])
        start = time.perf_counter()
        result = seat_refine.refine_seat(rgb, record["joint_pos"], record["seat"], record["prior"])
        elapsed = (time.perf_counter() - start) * 1000
        truth = np.array(record["truth"])
        error = None if result is None else np.linalg.norm(np.array(result[:2]) - truth[:2]) * 1000
        yaw_error = None if result is None or not record["seat"].startswith("hex") else abs((result[2] - truth[2] + math.pi / 6) % (math.pi / 3) - math.pi / 6) * 180 / math.pi
        rows.append(dict(**record, result=result, prior_error_mm=float(np.linalg.norm(prior[:2] - truth[:2]) * 1000),
                         error_mm=None if error is None else float(error), yaw_error_deg=yaw_error, latency_ms=elapsed))
        im = Image.fromarray(rgb).copy()
        draw = ImageDraw.Draw(im)
        for p, colour in ((truth, "lime"), (prior, "orange"), (result, "magenta")):
            if p is None:
                continue
            uv, _ = geom.project(geom.wrist_camera(record["joint_pos"]), geom.focal("wrist"), [[p[0], p[1], record["top_z"]]])
            x, y = uv[0] - .5
            draw.line((x-5, y, x+5, y), fill=colour, width=1)
            draw.line((x, y-5, x, y+5), fill=colour, width=1)
        draw.rectangle((0, 0, 640, 19), fill="black")
        draw.text((5, 3), f"{record['room']} {record['seat']} " + ("NONE" if error is None else f"{error:.3f} mm"), fill="white")
        im.save(out / record["image"], quality=90)
        if len(previews) < 24:
            previews.append(im.resize((320, 180)))
    groups = []
    for room in sorted({r["room"] for r in rows}) + ["all"]:
        for kind in ("bore", "hex", "all"):
            selected = [r for r in rows if (room == "all" or r["room"] == room) and (kind == "all" or r["seat"].startswith(kind))]
            if not selected:
                continue
            errors = [r["error_mm"] for r in selected if r["error_mm"] is not None]
            yaw = [r["yaw_error_deg"] for r in selected if r["yaw_error_deg"] is not None]
            groups.append(dict(room=room, kind=kind, n=len(selected), accepted=len(errors),
                               prior_median_mm=float(np.median([r["prior_error_mm"] for r in selected])),
                               median_mm=None if not errors else float(np.median(errors)),
                               p95_mm=None if not errors else float(np.percentile(errors, 95)),
                               max_mm=None if not errors else float(max(errors)),
                               within_half_mm=sum(e <= .5 for e in errors),
                               yaw_median_deg=None if not yaw else float(np.median(yaw)),
                               yaw_p95_deg=None if not yaw else float(np.percentile(yaw, 95)),
                               latency_p95_ms=float(np.percentile([r['latency_ms'] for r in selected], 95))))
    def fmt(v):
        return "—" if v is None else f"{v:.3f}"
    lines = ["| Room | Seats | Accepted / views | Prior median mm | Refined median / p95 / max mm | ≤0.5 mm / all views | Hex yaw median / p95 ° | CPU p95 ms |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for g in groups:
        lines.append(f"| {g['room']} | {g['kind']} | {g['accepted']} / {g['n']} | {fmt(g['prior_median_mm'])} | {fmt(g['median_mm'])} / {fmt(g['p95_mm'])} / {fmt(g['max_mm'])} | {g['within_half_mm']} / {g['n']} | {fmt(g['yaw_median_deg'])} / {fmt(g['yaw_p95_deg'])} | {fmt(g['latency_p95_ms'])} |")
    protocol_path = data / "protocol.json"
    protocol = json.loads(protocol_path.read_text()) if protocol_path.exists() else {"description": "Protocol not recorded; inspect manifest.json."}
    report = "\n".join(lines) + "\n\nErrors are against simulator seat centres, in the robot base frame. " + \
        "None counts as rejected, not as an accurate result. Yaw is a flat normal modulo 60°. " + \
        protocol["description"] + "\n"
    (out / "results.json").write_text(json.dumps(dict(protocol=protocol, groups=groups, rows=rows), indent=2, allow_nan=False))
    (out / "results.md").write_text(report)
    if previews:
        sheet = Image.new("RGB", (4 * 320, math.ceil(len(previews) / 4) * 180))
        for i, im in enumerate(previews):
            sheet.paste(im, (i % 4 * 320, i // 4 * 180))
        sheet.save(out / "preview.jpg", quality=90)
    print(report)
    return groups


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    evaluate(args.data, args.out)
