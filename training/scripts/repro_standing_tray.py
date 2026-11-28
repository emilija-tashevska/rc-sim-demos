"""Reproduce standing-tray tasks with separately pinned policy and task-pack source.

Only the harness reads simulator truth; policy code, actions, physics and safety remain unchanged.
The default sweep is u06/u07 seeds 0-3, using the exact hunt eval profile and no pose overrides.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import importlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import traceback
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def clean(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(clean(value), indent=2) + "\n")


def freeze(repo, revision, dest):
    sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", revision + "^{commit}"], text=True).strip()
    archive = subprocess.check_output(["git", "-C", str(repo), "archive", sha])
    dest.mkdir(parents=True, exist_ok=False)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tf:
        tf.extractall(dest, filter="data")
    return sha


def contacts(env, data):
    """Same contact-frame transform and sign convention as the engine SafetyMeter.

    TCP force is the norm of the VECTOR SUM; summing contact magnitudes is incorrect.
    Also keep part/support contacts so wedging can be distinguished from a fixture collision.
    """
    import mujoco
    model, meter = env.model, env._safety
    records = []
    net = np.zeros(3)
    wrench = np.empty(6)
    for i in range(data.ncon):
        contact = data.contact[i]
        g1, g2 = map(int, contact.geom)
        a, b = bool(meter.gripper_geom[g1]), bool(meter.gripper_geom[g2])
        if not (a or b or g1 in meter.part_of_geom or g2 in meter.part_of_geom):
            continue
        mujoco.mj_contactForce(model, data, i, wrench)
        world_on_second = np.asarray(contact.frame).reshape(3, 3).T @ wrench[:3]
        on_tool = world_on_second * (1 if b else -1) if a != b else np.zeros(3)
        net += on_tool
        if np.linalg.norm(world_on_second) < .01:
            continue
        records.append(dict(geom1=g1, geom2=g2,
                            name1=mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g1),
                            name2=mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g2),
                            body1=model.body(int(model.geom_bodyid[g1])).name,
                            body2=model.body(int(model.geom_bodyid[g2])).name,
                            distance_mm=float(contact.dist) * 1000, position_world=contact.pos.copy(),
                            force_norm_n=float(np.linalg.norm(world_on_second)),
                            force_on_body2_world_n=world_on_second.copy(),
                            tcp_vector_n=on_tool, contributes_tcp=a != b))
    return records, net


def policy_state(policy):
    values = {k: getattr(policy, k, None) for k in
              ("phase", "target", "goal", "fixture", "placed", "n_goals", "done_goals", "blocked", "cmd")}
    skill = getattr(policy, "skill", None)
    if skill is not None and hasattr(skill, "info"):
        values["skill"] = {"type": type(skill).__name__, "state": getattr(skill, "state", None),
                           "info": skill.info, "bore": getattr(skill, "bore", None)}
    return clean(values)


def snapshot(env):
    import mujoco
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(env.model, spec))
    mujoco.mj_getState(env.model, env.data, state, spec)
    goals = []
    for state_goal in env.evaluate().goals:
        measures = []
        for m in env.goal_measures(state_goal.goal) or []:
            angular = m.label.endswith(("tilt", "flat alignment"))
            scale = 180 / math.pi if angular else 1000
            measures.append(dict(label=m.label, error=m.err * scale, tolerance=m.tol * scale,
                                 unit="deg" if angular else "mm"))
        goals.append(dict(part=state_goal.goal.part, seat=state_goal.goal.seat, met=state_goal.met,
                          released=state_goal.released, pose_ok=state_goal.pose_ok, measures=measures))
    return clean(dict(step=env.step_count, state_spec="mjSTATE_INTEGRATION", state_n=state.size,
                      state_z=base64.b64encode(zlib.compress(state.astype("<f8").tobytes())).decode(),
                      target=env.target.copy(), q_cmd=env.q_cmd.copy(), hold=env.hold,
                      hold_quality=env.hold_quality, hold_quality_limit=env.hold_quality_limit,
                      first_met=env._first_met, parts={p.name: dict(position=env.part_pose(p.name)[0],
                      rotation=env.part_pose(p.name)[1]) for p in env.task.parts},
                      joints=env.data.qpos[:6].copy(), grip_q=float(env.data.qpos[env.grip_qadr]),
                      gripperframe_world=env.data.site_xpos[env.tip].copy(),
                      protective_stop=env.protective_stop, goals=goals))


def make_scene(task, pack):
    from rc_engine.tasks.tabletop import TableTask, TabletopEnv
    from rc_engine.tasks.variation import load_eval_profile
    load_eval_profile(pack)
    entry = json.loads((pack / f"{task}.json").read_text())
    return TabletopEnv(TableTask.from_pack(entry, pack))


class StepLog(io.TextIOBase):
    def __init__(self, stream, env):
        self.stream, self.env, self.pending = stream, env, ""

    def write(self, text):
        self.pending += text
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            self.stream.write(f"[step {self.env.step_count:04d}] {line}\n")
            self.stream.flush()
        return len(text)

    def flush(self):
        self.stream.flush()


def run(args):
    sys.path[:0] = [str(args.policy), str(args.policy / "rc_sdk"), str(args.engine)]
    import mujoco
    from rc_engine.schema import encode_obs, parse_action
    from rc_engine.arm_limits import SAFETY_LIMITS

    pack = args.pack
    env = make_scene(args.task, pack)
    assert env.enforce_safety_stop
    env.configure_episode("three_view", None, None)
    options = {"profile": args.profile}
    raw = env.reset(args.seed, options=options)
    ep = env.episode
    rec = dict(task=args.task, seed=args.seed, room=ep.room, policy_commit=args.commit, pack_commit=args.pack_commit,
               profile=args.profile, success=False, score=0., quality=0., doneness=0.,
               steps=0, calls=0, act_s=0., protective_stop=None, error=None)
    if pack is not None:
        write_json(args.out / "task-pack.json", json.loads((pack / f"{args.task}.json").read_text()))
        write_json(args.out / "eval-profile.json", json.loads((pack / "profiles/eval.json").read_text()))
    write_json(args.out / "initial.json", dict(snapshot=snapshot(env), instruction=ep.instruction,
               fixture=vars(ep.fixture), active_clutter=env.active_clutter,
               options=options, safety_limits=SAFETY_LIMITS, mujoco=mujoco.__version__))
    t0 = time.monotonic()
    with (args.out / "physics.jsonl").open("w") as physics, (args.out / "contacts.jsonl").open("w") as trace, \
            (args.out / "calls.jsonl").open("w") as calls, (args.out / "policy.log").open("w") as log:
        original_measure = env._safety.measure
        sample_index, previous_step = 0, -1
        sample_forces = []

        def measured(data):
            nonlocal sample_index, previous_step
            values = original_measure(data)
            sample_forces.append(float(values[0]))
            if not args.trace_contacts:
                return values
            step = env.step_count + 1
            sample_index = sample_index + 1 if previous_step == step else 0
            previous_step = step
            details, net = contacts(env, data)
            if abs(float(np.linalg.norm(net)) - values[0]) > 1e-7:
                raise AssertionError("contact evidence disagrees with the engine TCP-force meter")
            trace.write(json.dumps(clean(dict(step=step, sample=sample_index, time=data.time,
                                             measured=dict(zip(SAFETY_LIMITS, values)), net_tcp_vector_n=net,
                                             contacts=details))) + "\n")
            return values

        env._safety.measure = measured
        try:
            with contextlib.redirect_stdout(StepLog(log, env)), contextlib.redirect_stderr(StepLog(log, env)):
                manifest = json.loads((args.policy / "manifest.json").read_text())
                module, cls = manifest["entry_point"].split(":")
                policy = getattr(importlib.import_module(module), cls)()
                if hasattr(policy, "load"):
                    policy.load()
                obs = encode_obs(env.spec, 0, raw, 90)
                for role, b64 in obs["images"].items():
                    (args.out / f"initial_{role}.jpg").write_bytes(base64.b64decode(b64))
                physics.write(json.dumps(snapshot(env)) + "\n")
                while True:
                    before = policy_state(policy)
                    t = time.monotonic()
                    response = policy.act({**obs, "episode_id": f"safety-{args.task}-{args.seed}", "step": env.step_count})
                    rec["act_s"] += time.monotonic() - t
                    rec["calls"] += 1
                    actions = parse_action(response.get("action", response))
                    if not 1 <= len(actions) <= 16:
                        raise ValueError("invalid action chunk length")
                    calls.write(json.dumps(clean(dict(step=env.step_count, before=before, after=policy_state(policy),
                                                      response=response))) + "\n")
                    calls.flush()
                    if rec["act_s"] > args.act_budget:
                        rec["error"] = "cumulative act budget exceeded"
                        break
                    for i, action in enumerate(actions):
                        env.render = i == len(actions) - 1
                        sample_forces.clear()
                        result = env.step(action)
                        state = snapshot(env)
                        state["tcp_samples_n"] = list(sample_forces)
                        state["tcp_force_n"] = float(np.mean(sample_forces))
                        physics.write(json.dumps(state) + "\n")
                        rec.update(success=bool(result.success), score=float(result.score), steps=env.step_count,
                                   quality=float(result.quality), doneness=float(result.doneness),
                                   protective_stop=env.protective_stop)
                        if result.done:
                            break
                    physics.flush(); trace.flush()
                    env.render = True
                    if result.done:
                        break
                    obs = encode_obs(env.spec, env.step_count, result.obs, 90)
                final = encode_obs(env.spec, env.step_count, env._obs(), 90)
                for role, b64 in final["images"].items():
                    (args.out / f"final_{role}.jpg").write_bytes(base64.b64decode(b64))
        except Exception:
            rec["error"] = traceback.format_exc()
            log.write(rec["error"])
        finally:
            env._safety.measure = original_measure
    rec.update(steps=env.step_count, wall_s=time.monotonic() - t0, safety_peaks=env.safety_peaks,
               final=snapshot(env))
    write_json(args.out / "result.json", rec)
    env.close()
    print(json.dumps({k:v for k,v in rec.items() if k != "final"}), flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", required=True, type=Path)
    ap.add_argument("--repo", type=Path, default=ROOT)
    ap.add_argument("--policy-revision", default="1840425e2e913e6df72ceeb02453f39c25b3553b")
    ap.add_argument("--pack-revision", default="e079ed7a5bb4f14a7e71e20dec4c08690c9a937c")
    ap.add_argument("--pack-root", default="eval/hunt")
    ap.add_argument("--tasks", nargs="+", default=["u06_m16_standing_in_tray", "u07_m24_standing_in_tray"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--profile", choices=("public", "eval"), default="eval")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--trace-contacts", action="store_true", help="also record every contact at every physics substep")
    ap.add_argument("--act-budget", type=float, default=60.)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--policy", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--pack", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--commit", help=argparse.SUPPRESS)
    ap.add_argument("--pack-commit", help=argparse.SUPPRESS)
    ap.add_argument("--task", help=argparse.SUPPRESS)
    ap.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if os.environ.get("RC_SAFETY_STOP") != "enforce":
        ap.error("set RC_SAFETY_STOP=enforce")
    if args.worker:
        raise SystemExit(1 if run(args).get("error") else 0)
    args.out.mkdir(parents=True, exist_ok=False)
    policy_dir, pack_dir = args.out / "policy-source", args.out / "pack-source"
    sha = freeze(args.repo, args.policy_revision, policy_dir)
    pack_sha = freeze(args.repo, args.pack_revision, pack_dir)
    pack = pack_dir / args.pack_root
    meta = dict(policy_commit=sha, pack_commit=pack_sha, pack_root=args.pack_root,
                profile=args.profile, engine=str(args.engine.resolve()), safety="enforce",
                act_budget=args.act_budget, reconstruction="exact pinned task pack and seed",
                policy_source="../../policy-source", pack_source="../../pack-source/" + args.pack_root,
                engine_sha256=hashlib.sha256(b"".join(p.read_bytes() for p in sorted(
                    (args.engine / "rc_engine").rglob("*.py")))).hexdigest(),
                profile_sha256=hashlib.sha256((pack / "profiles/eval.json").read_bytes()).hexdigest())
    write_json(args.out / "metadata.json", meta)
    results = []
    for task in args.tasks:
        for seed in args.seeds:
            dest = args.out / "episodes" / f"{task}__s{seed}"
            dest.mkdir(parents=True, exist_ok=False)
            write_json(dest / "metadata.json", dict(meta, task=task, seed=seed,
                task_sha256=hashlib.sha256((pack / f"{task}.json").read_bytes()).hexdigest()))
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--policy", str(policy_dir.resolve()),
                       "--pack", str(pack.resolve()), "--commit", sha, "--pack-commit", pack_sha,
                       "--engine", str(args.engine.resolve()), "--out", str(dest.resolve()),
                       "--task", task, "--seed", str(seed), "--profile", args.profile,
                       "--act-budget", str(args.act_budget)]
            if args.trace_contacts:
                command.append("--trace-contacts")
            subprocess.run(command, check=True)
            results.append(json.loads((dest / "result.json").read_text()))
            write_json(args.out / "results.json", dict(metadata=meta, episodes=results))


if __name__ == "__main__":
    main()
