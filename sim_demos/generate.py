"""Generate scripted demos in the official engine and save successful episodes as raw pickles.

  MUJOCO_GL=egl PYTHONPATH=<pack>/engine:sim_demos python sim_demos/generate.py --task bolt_to_tray \
      --seeds 0:100 --workers 6 --out /data/sim_demos/raw

Every attempted seed gets a line in <out>/attempts.jsonl (success, steps, Q, timings).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

def _planner(task_id: str):
    from rcdemo import fixture, tray
    return {"bolt_to_tray": tray.run, "bolt_and_nut_to_fixture": fixture.run}[task_id]


def _part_meta(env) -> dict:
    goal_parts = [g.part for g in env.task.goals]
    tp = env.task.part(goal_parts[0])
    p, _ = env.part_pose(tp.name)
    meta = {"part": tp.name, "part_id": tp.part.part_id, "shape": tp.part.shape, "part_xy": [float(p[0]), float(p[1])],
            "goals": [{"part": g.part, "part_id": env.task.part(g.part).part.part_id, "seat": g.seat}
                      for g in env.task.goals]}
    if "tray" in env.seats:
        meta["tray_xy"] = [float(v) for v in env.seats["tray"].world((0.0, 0.0))[:2]]
    return meta


def work(args: tuple[str, int, str]) -> dict:
    task_id, seed, out = args
    from rc_engine.tasks import make_env
    from rcdemo.record import plan, record

    env = _ENVS.get(task_id) or _ENVS.setdefault(task_id, make_env(task_id))
    row: dict = {"task_id": task_id, "seed": seed}
    t0 = time.time()
    try:
        actions, res = plan(env, seed, _planner(task_id))
        plan_protective_stop = env.protective_stop
        plan_success = bool(res.success and plan_protective_stop is None)
        row.update(plan_s=round(time.time() - t0, 2), plan_success=plan_success,
                   plan_steps=len(actions), plan_protective_stop=plan_protective_stop)
        meta = _part_meta(env)
        if plan_success:
            t1 = time.time()
            ep, res2 = record(env, seed, actions)
            row.update(record_s=round(time.time() - t1, 1))
            safe = (
                ep.meta["max_tool0_speed_mps"] <= 0.5
                and ep.meta["min_safety_box_margin_m"] >= 0.0
                and ep.meta["joint_violation"] is None
                and ep.meta["protective_stop"] is None
            )
            ok = bool(res2 is not None and res2.success and res2.done and safe)
            ep.meta = {**meta, **ep.meta, "room": env.episode.room, "variant": env.variant,
                       "steps": len(ep.action), "quality": float(res2.quality),
                       "quality_limit": res2.quality_limit}
            row.update({**ep.meta, "success": ok})
            if not safe:
                row["rejection"] = "protective stop or tool0/safety-box/joint limit"
            if ok:
                with open(Path(out) / f"{task_id}_{seed:06d}.pkl", "wb") as f:
                    pickle.dump(ep, f)
        else:
            row.update(success=False, protective_stop=plan_protective_stop, room=env.episode.room, **meta)
    except Exception as exc:  # keep going; the attempt log records it
        row.update(success=False, error=f"{type(exc).__name__}: {exc}")
    return row


_ENVS: dict = {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="bolt_to_tray")
    ap.add_argument("--seeds", default="0:20", help="start:stop")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    lo, hi = (int(v) for v in a.seeds.split(":"))
    jobs = [(a.task, s, str(a.out)) for s in range(lo, hi)]
    n = ok = 0
    with mp.get_context("spawn").Pool(a.workers) as pool, open(a.out / "attempts.jsonl", "a") as log:
        for row in pool.imap_unordered(work, jobs):
            n += 1
            ok += bool(row.get("success"))
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(f"[{n}/{len(jobs)}] seed {row['seed']} success={row.get('success')} steps={row.get('steps')} "
                  f"Q={row.get('quality')} {row.get('error', '')}", flush=True)
    print(f"{a.task}: {ok}/{n} successful", flush=True)


if __name__ == "__main__":
    main()
