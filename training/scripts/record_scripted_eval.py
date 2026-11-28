"""Run scripted_eval unchanged, adding per-control-step state_z sidecars for diagnosis.

MUJOCO_GL=cgl python training/scripts/record_scripted_eval.py --engine-dir /path/to/engine \
    --tasks h01_m16_to_bore --seeds 0-3 --out /tmp/suite-with-states

This executes the policy and renders observations, unlike classify_failures.py.
Use the normal renderer outside the macOS sandbox. Default: one worker.
"""
from __future__ import annotations

import argparse
import base64
import json
import multiprocessing as mp
from pathlib import Path
import sys
import zlib

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scripted_eval


def snapshot(env, gripper=None, info=None):
    import mujoco
    state = np.empty(mujoco.mj_stateSize(env.model, mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(env.model, env.data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    ep = env.episode
    return dict(type="physics_state", step=env.step_count, snapshot_version=2,
                state_spec="mjSTATE_INTEGRATION", state_n=state.size,
                state_z=base64.b64encode(zlib.compress(state.astype("<f8").tobytes())).decode("ascii"),
                parts=[p.name for p in env.task.parts], variant=env.variant, room=ep.room,
                episode=dict(seed=ep.seed, profile=ep.profile), clutter=list(env.active_clutter),
                start_dist=list(env._start_dist), goal_first_met=list(env._first_met),
                **({"gripper_command": float(gripper)} if gripper is not None else {}), info=info or {})


def record_job(job, repo, engine, pack, out, enforce_budget, full_render):
    stem = f"{job['task']}__s{job['seed']}"
    if job["profile"] not in ("eval", "public"):
        stem += "__" + job["profile"]
    path = Path(out) / "journals" / (stem + ".states.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    original = scripted_eval._make_env
    with path.open("w") as stream:
        def make_env(task, pack_dir):
            env = original(task, pack_dir)
            reset, step = env.reset, env.step

            def recorded_reset(*args, **kwargs):
                obs = reset(*args, **kwargs)
                stream.write(json.dumps(snapshot(env)) + "\n")
                return obs

            def recorded_step(action):
                result = step(action)
                stream.write(json.dumps(snapshot(env, action.gripper, result.limits)) + "\n")
                return result

            env.reset, env.step = recorded_reset, recorded_step
            return env

        scripted_eval._make_env = make_env
        try:
            return scripted_eval.run_episode(job, repo, engine, pack, out, enforce_budget, full_render)
        finally:
            scripted_eval._make_env = original


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine-dir", type=Path, required=True)
    ap.add_argument("--repo", type=Path, default=scripted_eval.REPO)
    ap.add_argument("--pack", type=Path, default=scripted_eval.SUITE)
    ap.add_argument("--tasks", default="suite,regression")
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--profile", default="")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--enforce-act-budget", action="store_true")
    ap.add_argument("--full-render", action="store_true")
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("--workers must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    jobs = scripted_eval.build_jobs(args.tasks, scripted_eval.parse_seeds(args.seeds), args.pack, args.profile)
    jobs_args = [(j, str(args.repo.resolve()), str(args.engine_dir.resolve()), str(args.pack.resolve()),
                  str(args.out.resolve()), args.enforce_act_budget, args.full_render) for j in jobs]
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        results = pool.starmap(record_job, jobs_args)
    meta = dict(repo=str(args.repo.resolve()), commit=scripted_eval.git_desc(args.repo),
                engine=str(args.engine_dir.resolve()), pack=str(args.pack.resolve()), jobs=len(jobs),
                tasks=args.tasks, seeds=args.seeds, physics_sidecars=True, enforce_act_budget=args.enforce_act_budget)
    print(scripted_eval.write_report(results, args.out, meta))


if __name__ == "__main__":
    main()
