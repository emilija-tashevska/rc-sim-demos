"""Benchmark randomized explicit goals in the unmodified contestant-pack engine."""
from __future__ import annotations

import argparse
import math
from collections import Counter
from statistics import median
from time import perf_counter

import numpy as np

from . import plan_in_twin
from .validate import Arm, SURVEY_Q, _perceive, _replay

MATCHES = {
    "bolt_m16x50": "bore_m16", "bolt_m24x70": "bore_m24", "bolt_m30x100": "bore_m30",
    "nut_m24": "hex_m24", "nut_m30": "hex_m30", "nut_m36": "hex_m36", "washer_m33": "tray",
}
SPAWNS = ((0.49, -0.29), (0.69, -0.29), (0.85, -0.29), (0.62, -0.46), (0.80, -0.46))


def _scene(seed, tabletop):
    rng = np.random.default_rng(seed)
    count = int(rng.integers(1, 4))
    kinds = rng.choice(tuple(MATCHES), count + 1, replace=False).tolist()
    seats = ["tray" if rng.random() < 0.25 else MATCHES[kind] for kind in kinds[:count]]
    regions = rng.permutation(len(SPAWNS))[:count + 1]
    parts = tuple(
        tabletop.TaskPart(f"item{i}", tabletop.KIT[kind],
                          tabletop.Spawn(SPAWNS[region], (0.012, 0.012), rng.uniform(-math.pi, math.pi), 0.0))
        for i, (kind, region) in enumerate(zip(kinds, regions))
    )
    goals = tuple(tabletop.Goal(p.name, seat) for p, seat in zip(parts, seats))
    decoy = tabletop.Decoy(parts[-1].name, tuple(dict.fromkeys(seats)))
    clutter = tabletop.parse_clutter([{"part": "washer_m16"}, {"part": "nut_m20"}], tabletop.KIT)
    task = tabletop.TableTask("random_mixed", "Place the named fasteners in their seats.",
                              parts, goals, (decoy,), clutter=clutter)
    return task, list(zip(kinds, seats))


def _trial(seed, tabletop):
    task, goals = _scene(seed, tabletop)
    env = tabletop.TabletopEnv(task)
    try:
        env.render = False
        env.reset(seed, {"profile": "public"})
        arm = Arm(env)
        arm.joint_move(np.array(SURVEY_Q))
        arm.hold(20)
        obs = arm.last.obs
        fixture, parts = _perceive(env, np.random.default_rng(seed), noisy=False)
        start = perf_counter()
        actions = plan_in_twin(task.task_id, fixture, parts, obs.joint_pos, obs.gripper, goals=goals)
        elapsed = perf_counter() - start
        assert elapsed < 10.0, elapsed
        status, peak = _replay(env, actions) if actions else ("no_plan", 0.0)
        met = [False] * len(goals)
        if actions and status != "unsafe_replay" and env.last_eval.decoys_clear:
            met = [g.met for g in env.last_eval.goals]
        return goals, met, status, peak, elapsed, fixture, len(env.active_clutter)
    finally:
        env.close()


def main():
    from rc_engine.tasks import tabletop

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=36)
    parser.add_argument("--start-seed", type=int, default=0)
    args = parser.parse_args()
    if args.seeds < 1 or args.start_seed < 0:
        parser.error("--seeds must be positive and --start-seed nonnegative")
    counts, totals, placed, sizes = Counter(), Counter(), Counter(), Counter()
    fixtures, times = set(), []
    max_peak = 0.0
    for seed in range(args.start_seed, args.start_seed + args.seeds):
        goals, met, status, peak, elapsed, fixture, clutter = _trial(seed, tabletop)
        counts[status] += 1
        sizes[len(goals)] += 1
        fixtures.add(fixture)
        times.append(elapsed)
        max_peak = max(max_peak, peak)
        outcomes = []
        for (kind, seat), ok in zip(goals, met):
            key = f"tray/{kind}" if seat == "tray" else seat
            totals[key] += 1
            placed[key] += ok
            outcomes.append(f"{key}={'ok' if ok else 'miss'}")
        print(f"{seed:3d} {status:14s} {elapsed:.3f}s peak={peak:.3f}m/s clutter={clutter} "
              f"{' '.join(outcomes)}", flush=True)
    print(f"Success: {counts['success']}/{args.seeds}; {dict(counts)}; "
          f"planning median={median(times):.3f}s max={max(times):.3f}s; replay flange max={max_peak:.3f}m/s")
    print(f"Goal counts per scene: {dict(sorted(sizes.items()))}; distinct fixture poses: {len(fixtures)}")
    tray_keys = [key for key in totals if key.startswith("tray/")]
    print(f"tray overall: {sum(placed[k] for k in tray_keys)}/{sum(totals[k] for k in tray_keys)}")
    for key in sorted(totals):
        print(f"{key}: {placed[key]}/{totals[key]}")
    return int(not counts["success"] or counts["unsafe_replay"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
