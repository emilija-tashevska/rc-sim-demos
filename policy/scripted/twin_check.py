"""Simulate before you act: helpers for a skill to ask the twin (twin.check) which of its candidate plans seats the
part. Without the twin (import failed) `rank` keeps the skill's own order.

How a skill would call it (e.g. skill_hole, choosing the approach heading of the insert):

    from . import twin_check
    scn = twin_check.scene(policy.fixture, policy._last_q(), policy.gripper, goal, det, dets=survey_dets)
    cands = []
    for dpsi in (40, 30, 50):                          # 2-3 candidate approaches / grasp points
        ins = plan_insert(grasp_path[-1][0], dict(info), policy.fixture, dpsis=(dpsi,))
        if ins:
            cands.append((dpsi, grasp_path + ins))
    best = twin_check.rank(cands, scn, say=policy._say)[0]   # the first one the twin seats, else the skill's first
    # execute grasp_path, then (after the grip check) the insert for `best`

(`plan_insert(..., dpsis=...)` is the one-argument change the skill needs; it loops over DPSI_DEG today.)
"""
from __future__ import annotations

import math
import time

from . import twin_fallback

try:
    from twin.check import check
except Exception:  # optional: the policy runs without the twin
    check = None

MAX_CANDIDATES = 3
BUDGET_S = 6.0          # all candidates of one decision together (one check is ~0.3-0.8 s)


def scene(fixture, q, gripper, goal: dict, det: dict, dets=()) -> dict | None:
    """The perceived scene for twin.check: the goal's part ({"seat", "kind"}) at the skill's (close-up) detection,
    every other survey detection as an obstacle, parts already seated in their seats. None if nothing to place."""
    others = [d for d in dets if math.dist(d["xy"], det["xy"]) > 0.03]
    parts, goals = twin_fallback.twin_inputs([{**goal, "part": det}], [det] + others, fixture)
    if not goals:
        return None
    if parts[0]["state"] == "unknown":      # the skill has already judged it lying (it declines leaning bolts)
        parts[0] = {**parts[0], "state": "lying"}
    return dict(fixture=tuple(fixture), q=[float(v) for v in q], gripper=float(gripper), parts=parts, goals=goals)


def rank(candidates, scn, say=print) -> list:
    """candidates: [(label, plan)] in the skill's own order, plan = [(q, gripper), ...] from the scene's q.
    Returns the labels reordered: the first one the twin seats, then the rest in the skill's order. Stops at the
    first seated verdict; logs each as `twin check: <label> -> seated <bool>`."""
    labels = [c[0] for c in candidates]
    if check is None or scn is None:
        return labels
    t0 = time.monotonic()
    for label, plan in candidates[:MAX_CANDIDATES]:
        if time.monotonic() - t0 > BUDGET_S:
            break
        v = check(plan, scn)
        say(f"twin check: {label} -> seated {v['seated']} ({v['seconds']:.2f}s, collisions {v['collisions']}"
            f"{', protective stop' if v['protective_stop'] else ''})")
        if v["seated"]:
            return [label] + [x for x in labels if x != label]
    return labels


# ---------------------------------------------------------------- the retry loop (fallback.py) asks before each retry
# goal["attempt"] variants of skill_pocket: 0 normal, 1 grasp across the other flats, 2+ slow insert with a wiggle
POCKET_VARIANTS = ((0.0, 0.004, 0.0), (math.pi / 3, 0.004, 0.0), (0.0, 0.002, 0.0015))


def pocket_plans(q0, fixture, goal: dict, attempts) -> list:
    """[(attempt, plan)]: skill_pocket's look + pick + insert for each attempt variant (fixture-estimate seat)."""
    from . import skill_pocket as sp
    det, seat = goal["part"], goal["seat"]
    kind = next((k for k, v in sp.NUTS.items() if v[2] == seat), None)
    look = sp.plan_look(q0, det["xy"])
    if kind is None or look is None:
        return []
    nut = {"xy": list(det["xy"]), "flat_yaw": det.get("flat_yaw", 0.0), "kind": kind}
    out = []
    for a in attempts:
        off, slow, wiggle = POCKET_VARIANTS[min(a, len(POCKET_VARIANTS) - 1)]
        pick, _R = sp.plan_pick(look[-1][0], nut, flat_offset=off)
        ins = pick and sp.plan_insert(pick[-1][0], fixture, kind, seat, slow=slow, wiggle=wiggle)
        if ins:
            out.append((a, look + pick + ins))
    return out


def hole_variant(a: int) -> int:
    """skill_hole's variant for goal["attempt"] a: 0 default, 1 the other end as the head first, 2 grasp 4 mm higher +
    half-speed insert; further attempts alternate 1 and 2."""
    return 0 if a <= 0 else (1 if a % 2 == 1 else 2)


def bore_plans(q0, fixture, goal: dict, attempts) -> list:
    """[(attempt, plan)]: skill_hole's close-up look + grasp + insert for each attempt's variant, one plan per distinct
    variant (lowest attempt first). Built from skill_hole's public planners only. In the perceived scene the head is
    where the detection says, so variant 1's flipped grasp closes on nothing and the skill then grasps the detected
    head end: its plan here is variant 0's."""
    from . import skill_hole as sh
    det, seat = goal["part"], goal["seat"]
    look = sh.inspect_path(q0, det["xy"])
    q = look[-1] if look else q0
    out, seen = [], set()
    for a in attempts:
        v = hole_variant(a)
        if v in seen:
            continue
        seen.add(v)
        g = sh.plan_grasp(q, det, seat, z_off=0.004 if v == 2 else 0.0)
        if g is None:
            continue
        grasp, info = g
        info["seat"] = seat
        ins = sh.plan_insert(grasp[-1][0], info, fixture,
                             insert_step=sh.INSERT_STEP / 2 if v == 2 else sh.INSERT_STEP)
        if ins:
            out.append((a, [(p, 1.0) for p in look or []] + grasp + ins))
    return out


PLANNERS = {"hex_m24": pocket_plans, "hex_m30": pocket_plans, "hex_m36": pocket_plans,
            "bore_m16": bore_plans, "bore_m24": bore_plans, "bore_m30": bore_plans}


def choose_attempt(p, goal: dict, obs, candidates) -> int:
    """fallback.choose_attempt for the retry loop: candidates are the untried attempt numbers, lowest first. On a
    retry (attempt 0 already tried), simulate each candidate's plan from the perceived scene and take the first the
    twin seats; on the first attempt, or with no twin / no plans for the seat, the lowest candidate."""
    planner = PLANNERS.get(goal["seat"])
    if candidates[0] == 0 or check is None or planner is None or p.fixture is None:
        return candidates[0]
    try:
        scn = scene(p.fixture, p._last_q(), p.gripper, goal, goal["part"], getattr(p, "dets", None) or ())
        order = rank(planner(p._last_q(), p.fixture, goal, candidates), scn, say=p._say)
        return int(order[0]) if order else candidates[0]     # no plan for any candidate: the skill's own order
    except Exception as e:                    # the twin must never stop the policy
        p._say(f"twin check failed: {e!r}")
        return candidates[0]
