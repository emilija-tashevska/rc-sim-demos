"""Render recorded public-seed states and replay one control step with its exact action.

MUJOCO_GL=cgl RC_SAFETY_STOP=enforce python training/scripts/inspect_safety_episode.py \
  /tmp/tray-stop/<commit-prefix> --steps 69,70 --replay-step 70 --out /tmp/tray-contact-frames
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
from PIL import Image

import replay_safety_episode as record


def restore(env, row):
    import mujoco
    state = np.frombuffer(zlib.decompress(base64.b64decode(row["state_z"])), dtype="<f8")
    if len(state) != row["state_n"]:
        raise ValueError("wrong state length")
    mujoco.mj_setState(env.model, env.data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(env.model, env.data)
    env.target = np.asarray(row["target"], float)
    env.q_cmd = np.asarray(row["q_cmd"], float)
    env.step_count = row["step"]
    env.hold = row["hold"]
    # Older journals support physics/pose replay, but do not retain the hold's score minimum.
    env.hold_quality = row.get("hold_quality", 1.)
    env.hold_quality_limit = row.get("hold_quality_limit")
    env._first_met = row["first_met"]
    env.protective_stop = row["protective_stop"]


def replay_step(env, before, action):
    """Keep the original safety meter and all engine physics; only tap its samples."""
    restore(env, before)
    env.render = False
    env.safety_peaks = dict.fromkeys(env.safety_peaks, 0.)
    samples = []
    original = env._safety.measure

    def measured(data):
        values = original(data)
        details, net = record.contacts(env, data)
        samples.append(dict(tcp_force_n=values[0], tcp_vector_n=net, contacts=details))
        return values

    env._safety.measure = measured
    try:
        result = env.step(action)
    finally:
        env._safety.measure = original
    return dict(step=env.step_count, protective_stop=result.limits.get("protective_stop"),
                mean_tcp_force_n=float(np.mean([r["tcp_force_n"] for r in samples])),
                samples=samples, final_joints=env.data.qpos[:6].copy(),
                final_parts={p.name: env.part_pose(p.name)[0] for p in env.task.parts})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("episode", type=Path)
    ap.add_argument("--steps", default="")
    ap.add_argument("--replay-step", type=int)
    ap.add_argument("--replay-range", help="inclusive START:STOP; independently replay each saved control step")
    ap.add_argument("--detect", action="store_true", help="repeat frozen-policy perception and body visibility")
    ap.add_argument("--local-steps", default="", help="comma-separated close-up steps for detect_parts(local=True)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if os.environ.get("RC_SAFETY_STOP") != "enforce":
        ap.error("set RC_SAFETY_STOP=enforce")
    meta = json.loads((args.episode.parent / "metadata.json").read_text())
    initial = json.loads((args.episode / "initial.json").read_text())
    sys.path[:0] = [str(args.episode / "policy-source"), str(args.episode / "policy-source/rc_sdk"), meta["engine"]]
    from rc_engine.schema import parse_action, _jpeg_b64
    import mujoco
    recipe_file = args.episode.parent / "recipe.json"
    recipe = json.loads(recipe_file.read_text()) if recipe_file.exists() else None
    pack = args.episode / "policy-source/eval/hidden_suite" if meta.get("suite") else None
    env = record.make_scene(meta["task"], recipe, pack)
    env.reset(meta["seed"], options=initial["options"])
    rows = {r["step"]: r for r in (json.loads(line) for line in (args.episode / "physics.jsonl").read_text().splitlines())}
    args.out.mkdir(parents=True, exist_ok=False)
    visibility = []
    local_steps = {int(s) for s in args.local_steps.split(",") if s}
    try:
        for step in (int(s) for s in args.steps.split(",") if s):
            restore(env, rows[step])
            for camera in ("wrist", "right", "side"):
                rgb = env._grab(env.data, camera, (640, 360))
                Image.fromarray(rgb).save(args.out / f"step{step}_{camera}.png")
                if camera == "wrist" and args.detect:
                    from policy.scripted import perception
                    rgb = np.array(Image.open(io.BytesIO(base64.b64decode(_jpeg_b64(rgb, 90)))))
                    dets = perception.detect_parts(rgb, env.data.qpos[:6], local=step in local_steps)
                    renderer = env._renderer(640, 360)
                    renderer.enable_segmentation_rendering()
                    renderer.update_scene(env.data, camera="wrist")
                    seg = renderer.render().copy()
                    renderer.disable_segmentation_rendering()
                    counts = {name: int((np.isin(seg[:, :, 0], np.where(env.model.geom_bodyid == body)[0]) &
                                        (seg[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM)).sum())
                              for name, body in env.part_body.items()}
                    masked = {name: int((np.isin(seg[:, :, 0], np.where(env.model.geom_bodyid == body)[0]) &
                                        (seg[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM) & perception._robot_mask()).sum())
                              for name, body in env.part_body.items()}
                    cid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
                    rotation = env.data.cam_xmat[cid].reshape(3, 3)
                    focal = 180 / np.tan(np.radians(env.model.cam_fovy[cid]) / 2)
                    projections = {}
                    for name, body_id in env.part_body.items():
                        xyz = rotation.T @ (env.data.xpos[body_id] - env.data.cam_xpos[cid])
                        if xyz[2] >= 0:
                            continue
                        uv = np.array([320 + focal * xyz[0] / -xyz[2], 180 - focal * xyz[1] / -xyz[2]])
                        u, v = np.rint(uv).astype(int)
                        gid, objtype = seg[v, u] if 0 <= v < 360 and 0 <= u < 640 else (-1, -1)
                        surface = env.model.body(int(env.model.geom_bodyid[gid])).name if (
                            objtype == mujoco.mjtObj.mjOBJ_GEOM and gid >= 0) else None
                        projections[name] = dict(uv=uv, surface_at_center=surface)
                    center_bodies = []
                    for detection in dets:
                        u, v = np.rint(detection["uv"]).astype(int)
                        gid, objtype = seg[v, u] if 0 <= v < 360 and 0 <= u < 640 else (-1, -1)
                        body = env.model.body(int(env.model.geom_bodyid[gid])).name if (
                            objtype == mujoco.mjtObj.mjOBJ_GEOM and gid >= 0) else None
                        center_bodies.append(body)
                    visibility.append(dict(step=step, visible_part_pixels=counts, detections=dets,
                                           detection_center_bodies=center_bodies, part_center_projections=projections,
                                           visible_pixels_excluded_by_robot_mask=masked))
        if args.detect:
            record.write_json(args.out / "visibility.json", visibility)
        replay_steps = [] if args.replay_step is None else [args.replay_step]
        if args.replay_range:
            start, stop = map(int, args.replay_range.split(":"))
            replay_steps += list(range(start, stop + 1))
        for step in dict.fromkeys(replay_steps):
            action = None
            for call in (json.loads(line) for line in (args.episode / "calls.jsonl").read_text().splitlines()):
                actions = parse_action(call["response"].get("action", call["response"]))
                if call["step"] < step <= call["step"] + len(actions):
                    action = actions[step - call["step"] - 1]
                    break
            if action is None:
                raise ValueError("no recorded action for replay step")
            replay = replay_step(env, rows[step - 1], action)
            np.testing.assert_allclose(replay["final_joints"], rows[step]["joints"], atol=1e-10, rtol=0)
            for name, position in replay["final_parts"].items():
                np.testing.assert_allclose(position, rows[step]["parts"][name]["position"], atol=1e-8, rtol=0)
            observed = [json.loads(line)["measured"]["tcp_force_n"]
                        for line in (args.episode / "contacts.jsonl").read_text().splitlines()
                        if json.loads(line)["step"] == step]
            if observed:
                np.testing.assert_allclose(replay["mean_tcp_force_n"], np.mean(observed), atol=1e-6, rtol=0)
            record.write_json(args.out / (f"replay-step{step}.json" if args.replay_range else "replay.json"), replay)
            print(f"Step {step} reproduced: {replay['mean_tcp_force_n']:.6f} N; {replay['protective_stop']}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
