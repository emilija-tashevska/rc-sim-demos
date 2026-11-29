"""Replay selected recorded steps, render the wrist, and inspect detector/visibility evidence.

MUJOCO_GL=cgl RC_SAFETY_STOP=enforce python training/scripts/inspect_fixture_repro.py \
    /path/to/fixture-repro-results --rep 3 --steps 237,418 --out /tmp/repro-frames

Reads the frozen policy and engine recorded by fixture_repros.py; never executes policy actions.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
from pathlib import Path
import sys
import zlib

import numpy as np
from PIL import Image, ImageDraw

import fixture_repros as repro


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("--rep", type=int, required=True, choices=(2, 3, 4))
    ap.add_argument("--room", default="workshop", choices=repro.ROOMS)
    ap.add_argument("--steps", required=True, help="comma separated control steps")
    ap.add_argument("--local-steps", default="237", help="steps at which to use detect_parts(local=True)")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if os.environ.get("RC_SAFETY_STOP") != "enforce":
        ap.error("set RC_SAFETY_STOP=enforce")
    meta = json.loads((args.run / "metadata.json").read_text())
    frozen = args.run / "policy-source"
    sys.path[:0] = [str(frozen), str(frozen / "rc_sdk"), meta["engine"]]
    import mujoco
    from policy.scripted import perception
    from rc_engine.schema import _jpeg_b64

    folder = args.run / f"rep{args.rep}__{args.room}"
    recipe = json.loads((folder / "recipe.json").read_text())
    steps = {int(s) for s in args.steps.split(",")}
    local = {int(s) for s in args.local_steps.split(",") if s}
    args.out.mkdir(parents=True, exist_ok=False)
    env = repro.make_env(recipe, args.room)
    reports = []
    try:
        with (folder / "states.jsonl").open() as source:
            for line in source:
                row = json.loads(line)
                step = row["step"]
                if step not in steps:
                    continue
                state = np.frombuffer(zlib.decompress(base64.b64decode(row["state_z"])), dtype="<f8")
                mujoco.mj_setState(env.model, env.data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
                mujoco.mj_forward(env.model, env.data)
                rgb = env._grab(env.data, "wrist", (640, 360))
                # Match the JPEG round-trip seen by the policy, including its compression artifacts.
                jpeg = base64.b64decode(_jpeg_b64(rgb, meta["jpeg_quality"]))
                (args.out / f"step{step}.jpg").write_bytes(jpeg)
                rgb = np.array(Image.open(io.BytesIO(jpeg)))
                dets = perception.detect_parts(rgb, env.data.qpos[:6], local=step in local)
                renderer = env._renderer(640, 360)
                renderer.enable_segmentation_rendering()
                renderer.update_scene(env.data, camera="wrist")
                seg = renderer.render().copy()
                renderer.disable_segmentation_rendering()
                counts = {}
                for name, body in env.part_body.items():
                    geoms = np.where(env.model.geom_bodyid == body)[0]
                    counts[name] = int((np.isin(seg[:, :, 0], geoms) &
                                       (seg[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM)).sum())
                labelled = Image.fromarray(rgb)
                draw = ImageDraw.Draw(labelled)
                draw.rectangle((0, 0, 640, 16), fill="black")
                draw.text((4, 2), "Projected body centres (markers can be occluded by the fixture)", fill="white")
                cam = env.model.camera("wrist").id
                origin = env.data.cam_xpos[cam]
                rotation = env.data.cam_xmat[cam].reshape(3, 3)
                focal = 180 / np.tan(np.radians(env.model.cam_fovy[cam]) / 2)
                for name in ("small_bolt", "nut"):
                    point = (env.data.xpos[env.part_body[name]] - origin) @ rotation
                    if point[2] >= 0:
                        continue
                    u, v = 320 + focal * point[0] / -point[2], 180 - focal * point[1] / -point[2]
                    if 0 <= u < 640 and 0 <= v < 360:
                        draw.ellipse((u - 6, v - 6, u + 6, v + 6), outline="red", width=2)
                        draw.text((u + 8, v), name, fill="red")
                labelled.save(args.out / f"step{step}-labelled.png")
                reports.append(dict(step=step, visible_part_pixels=counts, detections=repro.jsonable(dets)))
        if {r["step"] for r in reports} != steps:
            raise ValueError("one or more requested steps are missing from the recording")
        repro.write_json(args.out / "visibility.json", reports)
    finally:
        env.close()
    print(f"Inspected {len(reports)} recorded steps: {args.out}")


if __name__ == "__main__":
    main()
