"""Simulate before you act: a skill hands its candidate plans to the twin (twin.check) and runs the first one the
twin seats. Without the twin (import failed) every call is a no-op and the skill keeps its own order."""
from __future__ import annotations

import math
import time

from . import twin_fallback

try:
    from twin.check import check
except Exception:  # optional: the policy runs without the twin
    check = None

MAX_CANDIDATES = 3
BUDGET_S = 6.0          # all candidates of one decision together (each check is ~0.3-0.5 s)


def scene(policy, goal: dict, det: dict) -> dict | None:
    """The perceived scene for twin.check: the goal's part at the skill's (close-up) detection, every other survey
    detection as an obstacle, parts already seated in their seats."""
    others = [d for d in (getattr(policy, "dets", None) or []) if math.dist(d["xy"], det["xy"]) > 0.03]
    parts, goals = twin_fallback.twin_inputs([{**goal, "part": det}], [det] + others, policy.fixture)
    if not goals:
        return None
    parts[0] = {**parts[0], "state": "lying"} if parts[0]["state"] == "unknown" else parts[0]
    return dict(fixture=policy.fixture, q=[float(v) for v in policy._last_q()], gripper=float(policy.gripper),
                parts=parts, goals=goals)


def rank(policy, candidates, scn, say=print):
    """candidates: [(label, plan)] in the skill's own order. Returns the labels reordered: the ones the twin seats
    first (in the skill's order), then the rest. Logs every verdict as `twin check: <label> -> seated <bool>`."""
    if check is None or scn is None or not candidates:
        return [c[0] for c in candidates]
    t0, good, bad = time.monotonic(), [], []
    for label, plan in candidates[:MAX_CANDIDATES]:
        if time.monotonic() - t0 > BUDGET_S:
            bad.append(label); continue
        v = check(plan, scn)
        say(f"twin check: {label} -> seated {v['seated']} ({v['seconds']:.2f}s, collisions {v['collisions']}"
            f"{', protective stop' if v['protective_stop'] else ''})")
        (good if v["seated"] else bad).append(label)
        if v["seated"]:
            break
    seen = set(good) | set(bad)
    return good + bad + [c[0] for c in candidates if c[0] not in seen]


def insert_candidates(q0, det, bore, fixture, grasp=None, n=MAX_CANDIDATES):
    """Hole skill: [(dpsi, grasp + insert plan)] for the first `n` feasible approach headings."""
    from . import skill_hole as sh
    if grasp is None:
        g = sh.plan_grasp(q0, det, bore)
        if g is None:
            return []
        grasp = g
    path, info = grasp
    out, start = [], 0
    while len(out) < n and start < len(sh.DPSI_DEG):
        ins_info = dict(info)
        ins = sh.plan_insert(path[-1][0], ins_info, fixture, dpsis=sh.DPSI_DEG[start:])
        if ins is None:
            break
        out.append((ins_info["dpsi"], path + ins))
        start = sh.DPSI_DEG.index(ins_info["dpsi"]) + 1
    return out
