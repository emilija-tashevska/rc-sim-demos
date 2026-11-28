"""Standing / leaning bolt pre-step: make a bolt graspable, then hand over to the normal path.

A bolt can start lying (graspable from above), standing on its head, or leaning on its head against the fixture's
lean face (fixture +x side). The top-down survey only gives a table-plane footprint, so it cannot tell these apart.

1. look:     from the survey view plus two wrist close-ups (offset along the lean face) intersect the camera rays
             through the bolt's pixel centroid: a 3D point on the bolt. Its height says lying vs upright; its distance
             from the lean face says leaning vs standing.
2. knock:    a leaning bolt is swept along the lean face with the closed gripper; a standing one (bore goals only:
             the tray path grasps it from above) at its upper shank. Directions avoid other parts and the robot base;
             plans the safety layer would refuse are skipped. Joint waypoints from `plan_knock`.
3. hand over: back to the survey. A bolt seen lying (or already checked) goes on to the tray path or the seat skill.
             The goal images match parts by where they started, so `relink` puts the knocked bolt back in the plan.
             Not for "stand it upright in the tray" instructions.

Hooks (policy survey phase): `goals = skill_standing.relink(self, goals, dets)` after planning, and
`if ... skill_standing.prestep(self, goals[0], obs, joints): return` before the goal branches. It runs itself through
policy.phase = "skill" / policy.skill like the seat skills.
"""
from __future__ import annotations

import math

import numpy as np

from . import geom, ik, motion, perception

TABLE_Z = -0.187
# kit bolts (engine manifest): across flats, length + head height
BOLTS = {16: (0.024, 0.060), 24: (0.036, 0.085), 30: (0.046, 0.1187)}
LEAN_FACE_X = 0.125       # fixture-local x of the lean face (block half length)
FACE_SPAN = 0.115         # half extent of the face along fixture y
LEAN_DIST = 0.10          # an upright bolt nearer the face than this leans on it
LOOK_OFFSETS = (-0.07, 0.07)
LOOK_Z = 0.12             # gripperframe height of the close-ups
MATCH_R = 0.06            # close-up detection within this of the survey footprint is the bolt
PAD_DROP = 0.131          # gripperframe -> bottom of the closed pads
HOVER_Z = 0.15
LEAD, FOLLOW = 0.08, 0.09  # sweep starts this far before the bolt and ends this far past it
SWEEP_STEP = 0.004        # m per 20 Hz step while pushing (0.08 m/s)
UPRIGHT_WORDS = ("upright", "stand", "on its head", "head down")
NEAR_BASE = 0.48          # a bolt landing this close to the robot base is hard to grasp safely
CLEAR_R = 0.10            # landing this far from every other part counts as clear
RELINK_R = 0.20           # a knocked bolt lands within this of where it stood
CHECKED_R = 0.04          # a survey footprint this near a checked lying bolt is not looked at again
MAX_LOOKS, MAX_KNOCKS = 3, 2
SETTLE = 6


# ------------------------------------------------------------------ geometry
def _face(fixture):
    """Lean face: a point on it, its outward normal, its direction along (world xy)."""
    fx, fy, fyaw = fixture
    n = np.array([math.cos(fyaw), math.sin(fyaw)])
    return np.array([fx, fy]) + LEAN_FACE_X * n, n, np.array([-n[1], n[0]])


def triangulate(views):
    """Least-squares point nearest the camera rays through each view's detection centroid; drops one outlier ray."""
    rays = []
    for q, d in views:
        if d is None:
            continue
        T = geom.wrist_camera(q)
        r = geom.ray(T, geom.focal("wrist"), np.asarray([d["uv"]], float))[0]
        rays.append((T[:3, 3], r / np.linalg.norm(r)))

    def solve(rs):
        A, b = np.zeros((3, 3)), np.zeros(3)
        for o, r in rs:
            M = np.eye(3) - np.outer(r, r)
            A += M; b += M @ o
        p = np.linalg.lstsq(A, b, rcond=None)[0]
        res = [float(np.linalg.norm((np.eye(3) - np.outer(r, r)) @ (p - o))) for o, r in rs]
        return p, res

    if len(rays) < 2:
        return None
    p, res = solve(rays)
    if len(rays) >= 3 and max(res) > 0.012:
        k = int(np.argmax(res))
        p, res = solve(rays[:k] + rays[k + 1:])
    return p


def classify(p, size: int, fixture) -> str:
    """lying | standing | leaning from a 3D point on the bolt (its visible centroid)."""
    if p is None:
        return "lying"
    af, full = BOLTS.get(size, BOLTS[30])
    h = float(p[2]) - TABLE_Z
    # lying: centroid ~ af/2 up; upright: ~ full/2 up. Threshold between them, biased toward lying (the default path).
    if h < 0.25 * af + 0.25 * full + 0.004 or h > full + 0.03:
        return "lying"
    o, n, along = _face(fixture)
    d, u = float((p[:2] - o) @ n), float((p[:2] - o) @ along)
    return "leaning" if -0.02 < d < LEAN_DIST and abs(u) < FACE_SPAN + 0.03 else "standing"


# ------------------------------------------------------------------ waypoints: lists of (absolute joint target, gripper)
def plan_looks(q0, xy, fixture):
    """Joint targets of the close-ups: the camera above the bolt, offset either way along the lean face."""
    _o, _n, along = _face(fixture)
    R = ik.rot_topdown(fixture[2])
    out, q = [], np.asarray(q0, float)
    for off in LOOK_OFFSETS:
        p = np.asarray(xy, float) + off * along
        t = ik.solve([p[0], p[1], LOOK_Z], R, q)
        if t is not None:
            out.append(t); q = t
    return out


def knock_dirs(p, state: str, size: int, fixture, avoid=()) -> list:
    """Unit sweep directions, best first: a landing spot clear of other parts, then the preferred order. A leaning
    bolt goes along the face (away from the fixture centre first); a standing one may also go away from the robot."""
    _af, full = BOLTS.get(size, BOLTS[30])
    _o, _n, along = _face(fixture)
    p = np.asarray(p, float)[:2]
    away = 1.0 if float((p - np.asarray(fixture[:2])) @ along) >= 0 else -1.0
    dirs = [away * along, -away * along]
    if state != "leaning" and np.linalg.norm(p) > 1e-6:
        dirs.append(p / np.linalg.norm(p))

    def room(d):
        land = p + d * full
        return min([float(np.linalg.norm(land - np.asarray(a, float))) for a in avoid] + [CLEAR_R])

    def near_base(d):
        return float(np.linalg.norm(p + d * full)) < NEAR_BASE

    return [d for _, d in sorted(enumerate(dirs), key=lambda e: (near_base(e[1]), -room(e[1]), e[0]))]


def plan_knock(q0, p, state: str, size: int, fixture, d=None):
    """Joint waypoints that sweep an upright bolt over: closed gripper, horizontal push away from the fixture centre,
    along the lean face. A leaning bolt is pushed at mid height just off the face, a standing one at its upper shank."""
    _af, full = BOLTS.get(size, BOLTS[30])
    o, n, along = _face(fixture)
    p = np.asarray(p, float)
    if d is None:
        d = knock_dirs(p, state, size, fixture)[0]
    d = np.asarray(d, float)
    if state == "leaning":
        off = max(float((p[:2] - o) @ n), 0.045)
        c = o + off * n + float((p[:2] - o) @ along) * along
        h = 0.5 * full
    else:
        c = p[:2]
        h = 0.75 * full
    z = max(TABLE_Z + h + PAD_DROP - 0.012, TABLE_Z + PAD_DROP + 0.008)
    yaw0 = math.atan2(geom.gripperframe(q0)[1, 1], geom.gripperframe(q0)[0, 1])
    yaw = math.atan2(d[1], d[0])
    if abs(math.remainder(yaw - yaw0, 2 * math.pi)) > math.pi / 2:
        yaw += math.pi                                       # gripper is symmetric about its finger axis
    R = ik.rot_topdown(yaw)
    a, b = c - LEAD * d, c + FOLLOW * d
    steps = [(np.asarray(q0, float), 0.0)] * 14             # close in place
    hop = motion.move_to(q0, [a[0], a[1], HOVER_Z], R)
    if hop is None:
        return None
    steps += [(q, 0.0) for q in hop]
    for target, step in (([a[0], a[1], z], 0.006), ([b[0], b[1], z], SWEEP_STEP), ([b[0], b[1], HOVER_Z], 0.008)):
        seg = motion.cart_path(steps[-1][0], target, R, step=step)
        if seg is None:
            return None
        steps += [(q, 0.0) for q in seg]
    return steps


# ------------------------------------------------------------------ policy glue
class _State:
    def __init__(self, episode):
        self.episode, self.looks, self.knocks, self.checked = episode, 0, 0, []
        self.views, self.pending, self.xy, self.size, self.look_q = [], [], None, 30, None
        self.avoid = []           # survey xy of the other parts
        self.knocked = None       # (goal, placed count) of the bolt last knocked flat


def _state(policy) -> _State:
    st = getattr(policy, "_standing_state", None)
    if st is None or st.episode != policy.episode:
        st = policy._standing_state = _State(policy.episode)
    return st


def _passes_safety(q0, steps) -> bool:
    """True when the safety layer would accept every step (it clears the queue on a refusal)."""
    try:
        from ..safety import limit_step
    except ImportError:  # pragma: no cover
        from policy.safety import limit_step
    q = np.asarray(q0, float)
    for t, _ in steps:
        while True:
            delta = np.clip(np.asarray(t, float) - q, -0.05, 0.05)
            d, ok = limit_step(q, delta)
            if not ok:
                return False
            q = q + d
            if np.abs(np.asarray(t, float) - q).max() < 1e-6 or not np.any(d):
                break
    return True


def _queue(policy, steps) -> None:
    for q, g in steps:
        policy.queue.append((np.asarray(q, float), float(g)))
    if steps:
        policy.gripper = float(steps[-1][1])


def _to_survey(policy) -> None:
    policy._push(motion.joint_path(policy._last_q(), perception.SURVEY_Q), 1.0)
    policy._hold(SETTLE, 1.0)
    policy.phase = "survey"


def relink(policy, goals: list, dets: list) -> list:
    """The goal images match a part by where it started, so a knocked bolt drops out of the plan: put it back."""
    st = getattr(policy, "_standing_state", None)
    if st is None or st.knocked is None or st.episode != policy.episode:
        return goals
    goal, placed = st.knocked
    if policy.placed != placed or any(g.get("kind") == "bolt" for g in goals):
        return goals
    o = np.asarray(goal["part"]["xy"], float)
    bolts = [d for d in dets if d["hole"] <= 0.05 and d["length"] > 0.03
             and np.linalg.norm(np.asarray(d["xy"]) - o) < RELINK_R]
    if not bolts:
        return goals
    d = min(bolts, key=lambda d: np.linalg.norm(np.asarray(d["xy"]) - o))
    return [dict(goal, part=d)] + list(goals)


def prestep(policy, goal: dict, obs, joints) -> bool:
    """For a bolt goal not yet checked: start the close-ups (True: the skill has taken over the episode)."""
    if goal.get("kind") != "bolt" or policy.fixture is None:
        return False
    text = (obs.get("instruction") or "").lower()
    if goal.get("seat") == "tray" and any(w in text for w in UPRIGHT_WORDS):
        return False                     # the tray should get it upright: a knocked-flat bolt can't be
    st = _state(policy)
    xy = np.asarray(goal["part"]["xy"], float)
    if st.looks >= MAX_LOOKS or any(np.linalg.norm(xy - c) < CHECKED_R for c in st.checked):
        return False
    st.looks += 1
    st.xy, st.size, st.goal = xy, int(goal.get("size") or 30), goal
    at_survey = np.abs(np.asarray(joints) - np.asarray(perception.SURVEY_Q)).max() < 0.01
    st.views = [(np.asarray(joints, float).copy(), goal["part"])] if at_survey and "uv" in goal["part"] else []
    if at_survey:
        from .policy import _rgb
        st.avoid = [d["xy"] for d in perception.detect_parts(_rgb(obs["images"]["wrist"]), joints)
                    if np.linalg.norm(np.asarray(d["xy"]) - xy) > 0.04]
    st.pending = plan_looks(policy._last_q(), xy, policy.fixture)
    if not st.pending:
        st.checked.append(xy); return False
    _next(policy, st)
    policy.skill, policy.phase = _look, "skill"
    return True


def _next(policy, st) -> None:
    st.look_q = st.pending.pop(0)
    policy._push(motion.joint_path(policy._last_q(), st.look_q), 1.0); policy._hold(SETTLE, 1.0)


def _look(policy, obs, joints) -> None:
    st = _state(policy)
    if np.abs(np.asarray(joints) - st.look_q).max() > 0.01:
        policy._hold(2); return
    from .policy import _rgb
    dets = [d for d in perception.detect_parts(_rgb(obs["images"]["wrist"]), joints) if d["pixels"] >= 40]
    near = sorted(dets, key=lambda d: np.linalg.norm(np.asarray(d["xy"]) - st.xy))
    if near and np.linalg.norm(np.asarray(near[0]["xy"]) - st.xy) < MATCH_R:
        st.views.append((np.asarray(joints, float).copy(), near[0]))
    if st.pending:
        _next(policy, st); return
    p = triangulate(st.views)
    state = classify(p, st.size, policy.fixture)
    policy._say(f"standing: bolt M{st.size} at {None if p is None else [round(float(v), 3) for v in p]} "
                f"({len(st.views)} views) -> {state}")
    if state == "lying" or st.knocks >= MAX_KNOCKS or (state == "standing" and st.goal.get("seat") == "tray"):
        # the tray path grasps a standing bolt from above; the knock is for leaning bolts and for the bore skill
        st.checked.append(st.xy)
        _to_survey(policy); return
    steps, why = None, []
    for d in knock_dirs(p, state, st.size, policy.fixture, st.avoid):
        steps = plan_knock(policy._last_q(), p, state, st.size, policy.fixture, d)
        why.append("ik" if steps is None else "safety")
        if steps is not None and _passes_safety(policy._last_q(), steps):
            policy._say(f"standing: knock {state} bolt, sweep toward {[round(float(v), 2) for v in d]} ({len(st.avoid)} other parts)")
            break
        steps = None
    if steps is None:
        policy._say(f"standing: no safe knock plan ({'/'.join(why)}); handing over"); st.checked.append(st.xy)
        _to_survey(policy); return
    st.knocks += 1
    st.knocked = (dict(st.goal), policy.placed)
    _queue(policy, steps)
    _to_survey(policy)
