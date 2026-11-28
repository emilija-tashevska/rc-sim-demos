"""How often twin.check's verdict matches the real engine: hole-skill / pocket-skill candidate plans from (noisy) ground-truth
scenes of eval/hidden_suite bore tasks, checked in the twin and executed in a separately seeded engine."""
from __future__ import annotations

import argparse
import math

import numpy as np

from .check import check
from .rc_engine.schema import JointDelta
from .rcdemo.arm import Arm
from .validate import SURVEY_Q, _pack_env, _perceive


def _bolt_det(env, name):
    pts, part = env.bolt_points(name), env._parts[name].part
    head, tip = pts["head"][:2], pts["tip"][:2]
    hd = math.atan2(*(head - tip)[::-1])
    return dict(xy=(0.5 * (head + tip)).tolist(), head_yaw=hd, length=float(np.linalg.norm(head - tip)),
                head_end=head.tolist(), tail_end=tip.tolist(), axis_yaw=hd, kind=part.part_id)


def candidates(q0, det, bore, fixture, n=3):
    """[(dpsi, grasp + insert plan)] for the hole skill's first `n` feasible approach headings."""
    from unittest.mock import patch
    from policy.scripted import skill_hole as sh
    g = sh.plan_grasp(q0, det, bore)
    if g is None:
        return []
    grasp, info = g
    out, todo = [], list(sh.DPSI_DEG)
    while len(out) < n and todo:
        ins_info = dict(info)
        with patch.object(sh, "DPSI_DEG", tuple(todo)):      # plan_insert tries DPSI_DEG in order
            ins = sh.plan_insert(grasp[-1][0], ins_info, fixture)
        if ins is None:
            break
        out.append((ins_info["dpsi"], grasp + ins))
        todo = todo[todo.index(ins_info["dpsi"]) + 1:]
    return out


def execute(env, seed, plan):
    env.reset(seed)
    arm = Arm(env); arm.joint_move(np.array(SURVEY_Q)); arm.hold(20)
    for qa, g in plan + [plan[-1]] * 10:
        env.step(JointDelta(tuple(float(v) for v in np.clip(np.asarray(qa) - env.target, -0.05, 0.05)), float(g)))
        if env.protective_stop is not None:
            break
    ev = env.evaluate()
    return all(gs.pose_ok for gs in ev.goals) and env.protective_stop is None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", default="h01_m16_to_bore,h02_m24_to_bore,h03_m30_to_bore")
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--exact", action="store_true")
    ap.add_argument("--variants", action="store_true", help="bores: skill_hole's retry variants, not dpsi headings")
    ap.add_argument("--yaw-offset", type=float, default=0.0, help="nut flat_yaw = engine yaw + this (deg)")
    args = ap.parse_args()
    lo, hi = map(int, args.seeds.split("-"))
    agree = total = 0
    times = []
    for task in args.tasks.split(","):
        for seed in range(lo, hi + 1):
            env = _pack_env(task); env.render = False
            env.reset(seed)
            arm = Arm(env); arm.joint_move(np.array(SURVEY_Q)); arm.hold(20)
            q0 = env.target.copy()
            fixture, parts = _perceive(env, np.random.default_rng(seed), not args.exact)
            goal = env.task.goals[0]
            ids = {tp.name: tp.part.part_id for tp in env.task.parts}
            scene = dict(fixture=fixture, q=q0, gripper=1.0, parts=parts, goals=[(ids[goal.part], goal.seat)])
            if goal.seat.startswith("hex"):     # skill_pocket's retry variants (goal["attempt"])
                from policy.scripted.twin_check import pocket_plans
                nut = next(p for p in parts if p["kind"] == ids[goal.part])
                det = {"xy": list(nut["xy"]), "flat_yaw": nut["yaw"] + math.radians(args.yaw_offset)}
                cands = pocket_plans(q0, fixture, {"part": det, "seat": goal.seat}, range(3))
            elif args.variants:                 # skill_hole's retry variants (goal["attempt"] 1, 2)
                from policy.scripted.twin_check import bore_plans
                cands = bore_plans(q0, fixture, {"part": _bolt_det(env, goal.part), "seat": goal.seat}, (1, 2))
            else:
                cands = candidates(q0, _bolt_det(env, goal.part), goal.seat, fixture)
            for dpsi, plan in cands:
                v = check(plan, scene)
                real = execute(env, seed, plan)
                times.append(v["seconds"])
                total += 1; agree += v["seated"] == real
                print(f"{task} s{seed} dpsi {dpsi:4d}: twin {v['seated']!s:5} real {real!s:5} "
                      f"{v['seconds']:.2f}s collisions {v['collisions']} stop {bool(v['protective_stop'])}", flush=True)
            env.close()
    print(f"verdict agreement {agree}/{total}; check time median {np.median(times):.2f}s max {max(times):.2f}s")


if __name__ == "__main__":
    main()
