"""Render recorded standing-tray states and replay one control step with its exact action.

MUJOCO_GL=cgl RC_SAFETY_STOP=enforce python training/scripts/inspect_standing_tray.py \
  /tmp/standing/episodes/u06_m16_standing_in_tray__s0 --replay-step 484 --out /tmp/contact
"""
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import sys
import zlib

import numpy as np
from PIL import Image

import repro_standing_tray as record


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
        np.testing.assert_allclose(np.linalg.norm(net), values[0], atol=1e-7, rtol=0)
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
    ap.add_argument("--engine", type=Path, help="override the recorded engine location (for portable evidence bundles)")
    ap.add_argument("--steps", default="")
    ap.add_argument("--replay-step", type=int)
    ap.add_argument("--replay-range", help="inclusive START:STOP; independently replay each saved control step")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if os.environ.get("RC_SAFETY_STOP") != "enforce":
        ap.error("set RC_SAFETY_STOP=enforce")
    meta = json.loads((args.episode / "metadata.json").read_text())
    if args.engine:
        meta["engine"] = str(args.engine.resolve())
    initial = json.loads((args.episode / "initial.json").read_text())
    sys.path.insert(0, meta["engine"])
    from rc_engine.schema import parse_action
    import mujoco
    pack = (args.episode / meta["pack_source"]).resolve()
    env = record.make_scene(meta["task"], pack)
    env.reset(meta["seed"], options=initial["options"])
    rows = {r["step"]: r for r in (json.loads(line) for line in (args.episode / "physics.jsonl").read_text().splitlines())}
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        for step in (int(s) for s in args.steps.split(",") if s):
            restore(env, rows[step])
            for camera in ("wrist", "right", "side"):
                rgb = env._grab(env.data, camera, (640, 360))
                Image.fromarray(rgb).save(args.out / f"step{step}_{camera}.png")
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
            np.testing.assert_allclose(replay["mean_tcp_force_n"], rows[step]["tcp_force_n"], atol=1e-6, rtol=0)
            record.write_json(args.out / (f"replay-step{step}.json" if args.replay_range else "replay.json"), replay)
            print(f"Step {step} reproduced: {replay['mean_tcp_force_n']:.6f} N; {replay['protective_stop']}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
