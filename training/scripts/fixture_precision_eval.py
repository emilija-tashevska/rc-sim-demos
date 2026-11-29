"""Run scripted_eval unchanged, adding ground-truth nut errors and diagnostic journals.

Simulator measurements stay in this harness; they are never supplied to the policy.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys

import numpy as np
import scripted_eval as evaluation


def serial(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: serial(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [serial(v) for v in value]
    return value


def measurements(env):
    rows = []
    for goal in env.task.goals:
        part = env._parts[goal.part].part
        if part.shape != "nut" or goal.seat not in env.seats:
            continue
        seat = env.seats[goal.seat]
        if seat.kind != "hex_pocket":
            continue
        pos, rot = env.part_pose(goal.part)
        yaw = (math.atan2(rot[1, 0], rot[0, 0]) - seat.flat_normal_yaw + math.pi / 6) % (math.pi / 3) - math.pi / 6
        rows.append(dict(part=goal.part, seat=goal.seat, xy=pos[:2], seat_xy=seat.xy,
                         offset_mm=(pos[:2] - seat.xy) * 1000,
                         position_mm=float(np.linalg.norm(pos[:2] - seat.xy) * 1000),
                         yaw_deg=float(abs(math.degrees(yaw))), signed_yaw_deg=math.degrees(yaw),
                         height_mm=float((pos[2] - seat.floor_z - part.thickness / 2) * 1000)))
    return serial(rows)


def worker(job, repo, engine, pack, out, detail):
    holder = {}
    original_make, original_load = evaluation._make_env, evaluation._load_policy
    stem = f"{job['task']}__s{job['seed']}"
    folder = Path(out) / "diagnostics" / stem
    folder.mkdir(parents=True, exist_ok=True)
    events = (folder / "events.jsonl").open("w")
    physics = (folder / "motion.jsonl").open("w")

    def make(task, packs):
        env = original_make(task, packs)
        holder["env"] = env
        assert env.enforce_safety_stop
        step = env.step

        def recorded(action):
            result = step(action)
            if detail:
                physics.write(json.dumps(serial(dict(step=env.step_count, grip=action.gripper,
                    nuts=measurements(env), tool=env.data.site_xpos[env.tip],
                    joints=env.data.qpos[:6], parts={p.name: env.part_pose(p.name)[0] for p in env.task.parts}))) + "\n")
            return result

        env.step = recorded
        return env

    def load(path):
        policy = original_load(path)
        act = policy.act

        def recorded(obs):
            env = holder["env"]
            response = act(obs)
            if detail:
                skill = getattr(policy, "skill", None)
                st = getattr(policy, "_pocket_state", None)
                info = dict(step=env.step_count, phase=policy.phase,
                    skill=getattr(skill, "__name__", type(skill).__name__),
                    state=getattr(skill, "state", None), fixture=getattr(policy, "fixture", None),
                    target=getattr(st, "target", None), nut_truth=measurements(env),
                    joints=env.data.qpos[:6], look_q=getattr(st, "look_q", None),
                    queue=len(policy.queue), det=getattr(skill, "det", None))
                events.write(json.dumps(serial(info)) + "\n")
                if policy.phase == "skill":
                    (folder / f"step{env.step_count:04d}.jpg").write_bytes(base64.b64decode(obs["images"]["wrist"]))
            return response

        policy.act = recorded
        return policy

    evaluation._make_env, evaluation._load_policy = make, load
    try:
        result = evaluation.run_episode(job, repo, engine, pack, out, enforce_budget=True)
        env = holder.get("env")
        result["nuts"] = measurements(env) if env is not None and hasattr(env, "episode") else []
        if env is not None:
            result["safety_peaks"] = env.safety_peaks
            result["quality_limit"] = env.hold_quality_limit
            if result["protective_stop"]:
                import mujoco
                contacts = []
                for c in env.data.contact:
                    force = np.zeros(6)
                    mujoco.mj_contactForce(env.model, env.data, len(contacts), force)
                    contacts.append(dict(geoms=[env.model.geom(int(g)).name for g in c.geom],
                        bodies=[env.model.body(int(env.model.geom_bodyid[g])).name for g in c.geom],
                        pos=c.pos.tolist(), force=force.tolist()))
                result["stop_contacts"] = contacts
        (Path(out) / "journals" / f"{stem}.result.json").write_text(json.dumps(result, indent=2))
        return result
    finally:
        evaluation._make_env, evaluation._load_policy = original_make, original_load
        events.close()
        physics.close()
        if holder.get("env") is not None:
            holder["env"].close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, default=evaluation.REPO)
    ap.add_argument("--engine-dir", required=True)
    ap.add_argument("--pack", type=Path, default=evaluation.SUITE)
    ap.add_argument("--tasks", default="bolt_and_nut_to_fixture")
    ap.add_argument("--seeds", default="0-15")
    ap.add_argument("--profile", default="eval")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--detail", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if os.environ.get("RC_SAFETY_STOP") != "enforce":
        ap.error("set RC_SAFETY_STOP=enforce")
    jobs = evaluation.build_jobs(args.tasks, evaluation.parse_seeds(args.seeds), args.pack, args.profile)
    args.out.mkdir(parents=True, exist_ok=False)
    params = [(j, str(args.repo.resolve()), str(Path(args.engine_dir).resolve()), str(args.pack.resolve()),
               str(args.out.resolve()), args.detail) for j in jobs]
    meta = dict(repo=str(args.repo), engine=args.engine_dir, profile=args.profile, tasks=args.tasks,
                seeds=args.seeds, safety="enforce", workers=args.workers)
    rows = []
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        pending = [pool.apply_async(worker, p) for p in params]
        for future in pending:
            r = future.get()
            rows.append(r)
            evaluation.write_report(rows, args.out, meta)
            print(f"{r['task']} s{r['seed']}: success={r['success']} score={r['score']:.3f} "
                  f"nut={[(round(n['position_mm'], 3), round(n['yaw_deg'], 2)) for n in r['nuts']]} "
                  f"stop={r['protective_stop']} error={r['error']}", flush=True)
    print(evaluation.summarize(rows), flush=True)


if __name__ == "__main__":
    main()
