"""Washer skills (deterministic, camera based), registered through ScriptedTray.SEAT_SKILLS.

Goals (the planner's {part, seat, kind="washer", on=...}):
- washer flat over a bore: seat bore_m16 / m24 / m30. The engine wants the washer flat on the block top, centred on
  the bore axis within 5 mm (M33 fits over all three bores, M20 over bore_m16).
- bolt through a washer into a bore: the washer goal comes first (handled here), the bolt goal {seat: bore, on: washer}
  is the hole skill's (`register` passes every non-washer goal to the skill it wraps).
- washer onto a standing bolt: seat None, on = the bolt's survey detection. The bolt stands on its head; the washer
  goes down over the shank (2-2.5 mm radial clearance) and rests on the head. `restack` turns the planner's
  "washer + bolt -> tray" reading of such an instruction into this goal.

Steps: [standing bolt: close-up over the tip, fit the bolt's silhouette ->] close-up over the washer, fit its ring ->
top-down grasp of the washer's rim near the table -> carry -> lower over the bore (or the bolt tip) -> open, retreat.
"""
from __future__ import annotations

import math
import re
import sys

import cv2
import numpy as np

from . import geom, ik, motion
from .perception import SURVEY_Q, fixture_points

try:
    from ..safety import inside
except ImportError:  # pragma: no cover
    from policy.safety import inside
from .seat_refine import refine_seat
from .skill_pocket import _queue, _rgb, _to_survey, look_target, part_mask, plan_look, seat_pose, tool_yaw

TABLE_Z = -0.187
# kit washers: outer diameter, inner diameter, thickness (engine assets/fasteners/manifest.json)
WASHERS = {33: (0.060, 0.034, 0.005), 20: (0.037, 0.021, 0.003), 16: (0.030, 0.017, 0.003), 12: (0.024, 0.013, 0.0025)}
# kit bolts: shank length, head height, across flats, shank diameter
BOLTS = {16: (0.05, 0.010, 0.024, 0.016), 24: (0.07, 0.015, 0.036, 0.024), 30: (0.10, 0.0187, 0.046, 0.030)}
PAD_DROP = 0.131          # gripperframe -> bottom of the closed pads
PAD_CLEAR = 0.0008        # pads this far above the table when grasping a washer
LOOK_Z = 0.15
CARRY_Z = 0.15
RELEASE_GAP = 0.001       # washer bottom this far above the block top when we let go
OVER_TIP = 0.008          # washer bottom this far below a standing bolt's tip when we let go
BOLT_LOOK_DIST = 0.22     # camera -> bolt tip
SEAT_LOOK_DIST, SEAT_PIXEL = 0.20, (320, 100)   # bore close-up (seat_refine's intended view)
MAX_SEAT_FIX = 0.008      # trust a measured bore centre this close to the fixture-fit prior
HELD = (0.12, 0.92)
MAX_ATTEMPTS = 3
PICK_FIXTURE_GAP = 0.10     # a washer closer than this to the block: fingers open along the block face
PICK_FIXTURE_MIN = 0.035    # closer still, even those hit it (force stop): no pick
CARRY_NEAR = 0.05          # over the target the pads touch the block: no drop check, the rest goes as one
CARRY_SEG = 6              # M20 carry steps between grip checks (a drop is looked for where it happened)
THIN_ATTEMPTS = 6           # a pinched M20 often squirts out on the lift; each retry turns the chord
THIN_CLEAR = 0.03           # washer bottom this far over the block during a thin-washer carry
THIN_GAP = 0.003            # release height for a thin washer: a few degrees of tip in the pinch must not touch the block
THIN_SLOW = 0.006           # m per step for a thin washer's last descent (less time in the pinch)
THIN_STEP = 0.004            # m per step for straight moves holding a thin (M20) washer
RETRY_YAW = (0.0, math.radians(11.25), math.radians(-5.6), math.radians(5.6), math.radians(-11.25), math.radians(16.9))   # pick chord per attempt (the rim is a 16-sided ring)
MAX_TRIES = 5
MAX_FIXES, FIX_TOL = 2, 0.0035
BOLT_MISS = 0.02            # a washer centred farther than this from the bolt is not on it
SEARCH_PIXELS = ((460, 255), (180, 255))     # survey-image pixels hidden by the gripper fingers             # parts looked at close up before giving up on finding the washer
CLOSE_STEPS, OPEN_STEPS, SETTLE = 16, 10, 6
ON_BOLT = re.compile(r"\bwashers?\b.*\b(onto|on to|on top of|over|on|down)\s+(?:the\s+|a\s+)?(?:standing\s+|upright\s+)?(bolt|screw)")


# ------------------------------------------------------------------ registry / planner glue
def register(skills: dict) -> dict:
    """SEAT_SKILLS with washer goals on the bores sent here (others to the skill already registered) and the
    washer-on-a-standing-bolt goal (seat None)."""
    out = dict(skills)
    for seat in ("bore_m16", "bore_m24", "bore_m30"):
        out[seat] = _wrap(skills.get(seat))
    out[None] = run
    return out


def _wrap(other):
    def skill(policy, goal, obs, joints):
        if goal.get("kind") == "washer":
            return run(policy, goal, obs, joints)
        return other(policy, goal, obs, joints) if other is not None else False
    return skill


def _blind_spot(i: int) -> dict:
    """Table point under survey finger i (SEARCH_PIXELS), as a placeholder detection."""
    T, f = geom.wrist_camera(SURVEY_Q), geom.focal("wrist")
    xy = geom.to_plane(T, f, np.array([SEARCH_PIXELS[i]], float), TABLE_Z)[0, :2]
    return {"xy": [float(xy[0]), float(xy[1])], "length": 0.0, "width": 0.0, "search": True}


def _ringness(d: dict) -> float:
    return d.get("hole", 0.0) - abs(d["length"] - d["width"]) / max(d["length"], 1e-3)


def _boltness(d: dict) -> float:
    return d["length"] / max(d["width"], 1e-3) + 10.0 * d["length"] - 3.0 * d.get("hole", 0.0)


def _same(a, b) -> bool:
    return a is not None and b is not None and math.hypot(a["xy"][0] - b["xy"][0], a["xy"][1] - b["xy"][1]) < 0.02


def _caller_policy():
    """The ScriptedTray whose survey called restack (its per-episode washer state)."""
    f = sys._getframe(2)
    while f is not None:
        o = f.f_locals.get("self")
        if o is not None and hasattr(o, "SEAT_SKILLS") and hasattr(o, "episode"):
            return o
        f = f.f_back
    return None


def restack(text: str, goals: list[dict], dets=(), policy=None) -> list[dict]:
    """Washer goals carry the other survey detections (`alts`: tried when the close-up shows no washer). "Drop the
    washer onto the (standing) bolt" - the planner reads washer + bolt -> tray, or misses the washer - becomes the
    stacked goal {washer, seat None, on: bolt}; never a tray goal for that bolt (moving it fails the task)."""
    t = (text or "").lower()
    dets = list(dets or ())
    policy = policy if policy is not None else _caller_policy()
    placed = _state(policy).placed_seats if policy is not None else set()     # washers this episode put down
    if ON_BOLT.search(t) and not re.search(r"\b(tray|hole|bore|pocket|fixture)\b", t):
        if None in placed:
            return []
        w = next((g["part"] for g in goals if g.get("kind") == "washer"), None)
        b = next((g["part"] for g in goals if g.get("kind") == "bolt"), None)
        if b is None:
            b = max((d for d in dets if not _same(d, w)), key=_boltness, default=None)
        if b is None:
            return []
        rest = [d for d in dets if not _same(d, b) and math.hypot(d["xy"][0] - b["xy"][0], d["xy"][1] - b["xy"][1]) > 0.04]
        if w is None:
            w = max(rest, key=_ringness, default=None)
        if w is None:       # the survey shows no washer: it lies under a finger
            w, rest = _blind_spot(0), [_blind_spot(1)]
        return [{"part": w, "seat": None, "kind": "washer", "size": 33, "on": b,
                 "on_alts": sorted((d for d in dets if not _same(d, b) and not _same(d, w)), key=_boltness, reverse=True),
                 "alts": sorted((d for d in rest if not _same(d, w)), key=_ringness, reverse=True)}]
    goals = [g for g in goals if not (g.get("kind") == "washer" and g.get("seat") in placed)]
    w_seat = next((g["seat"] for g in goals if g.get("kind") == "washer" and g.get("seat")), None) \
        or next((x for x in placed if x), None)
    if w_seat is None:
        # "bolt through the washer": the planner may keep only the bolt goal; the washer goes down first
        for i, g in enumerate(goals):
            if g.get("kind") == "bolt" and g.get("on") == "washer" and g.get("seat"):
                cand = sorted((d for d in dets if not any(_same(d, h["part"]) for h in goals)), key=_ringness, reverse=True)
                w = cand[0] if cand else _blind_spot(0)
                goals = goals[:i] + [{"part": w, "seat": g["seat"], "kind": "washer", "size": 33}] + goals[i:]
                break
    elif "through" in t:    # the bolt goes through the washer: same bore
        goals = [{**g, "seat": w_seat} if g.get("kind") == "bolt" and g.get("on") == "washer" else g for g in goals]
    out = []
    for g in goals:
        if g.get("kind") == "washer":
            taken = [h["part"] for h in goals if h is not g]
            # parts of the other goals last: the planner may have swapped the washer and the bolt
            g = {**g, "alts": sorted((d for d in dets if not _same(d, g["part"])),
                                     key=lambda d: (not any(_same(d, x) for x in taken), _ringness(d)), reverse=True)}
        out.append(g)
    return out


# ------------------------------------------------------------------ perception
def _blobs(rgb, joints, uv0, min_area=150, fill=True):
    from .perception import _robot_mask
    m = part_mask(rgb, _robot_mask())
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    ks = [k for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] >= min_area]
    if not ks:
        return None
    k = min(ks, key=lambda k: float(np.hypot(*(cent[k] - uv0))))
    blob = (lab == k).astype(np.uint8)
    cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if fill:
        cv2.drawContours(blob, cnts, -1, 1, -1)
    return blob, max(cnts, key=cv2.contourArea)


def measure_ring(rgb, joints, xy_guess, z0=TABLE_Z):
    """Centre (base xy) and size of a washer lying flat near xy_guess, from a close-up. None if not found."""
    T, f = geom.wrist_camera(joints), geom.focal("wrist")
    uv0, _ = geom.project(T, f, np.array([[xy_guess[0], xy_guess[1], z0]]))
    got = _blobs(rgb, joints, uv0[0])
    if got is None:
        return None
    blob, cnt = got
    raw = (_blobs(rgb, joints, uv0[0], fill=False) or (blob,))[0]
    hole = 1.0 - float(raw.sum()) / max(float(blob.sum()), 1.0)
    (_c, (w_, h_), _a) = cv2.minAreaRect(cnt)
    aspect = max(w_, h_) / max(min(w_, h_), 1.0)
    ys, xs = np.where(blob)
    c = geom.to_plane(T, f, np.array([[xs.mean(), ys.mean()]], float), z0 + 0.002)[0, :2]
    ring = geom.to_plane(T, f, cnt.reshape(-1, 2).astype(float), z0 + 0.002)[:, :2]
    od = 2.0 * math.sqrt(abs(cv2.contourArea(ring.astype(np.float32))) / math.pi)
    size = min(WASHERS, key=lambda s: abs(WASHERS[s][0] - od))
    return {"xy": [float(c[0]), float(c[1])], "od": od, "size": size, "hole": hole, "aspect": aspect,
            "ring": hole > 0.12 and aspect < 1.3 and abs(WASHERS[size][0] - od) < 0.006,
            "off": float(math.hypot(c[0] - xy_guess[0], c[1] - xy_guess[1]))}


def _bolt_mask(T, f, x, y, bolt, shape):
    L, hh, af, d = bolt
    a = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    m = np.zeros(shape, np.uint8)
    for r, z0, z1 in ((0.5 * d, TABLE_Z + hh, TABLE_Z + hh + L), (0.5 * af * 1.07, TABLE_Z, TABLE_Z + hh)):
        ring = np.c_[x + r * np.cos(a), y + r * np.sin(a)]
        pts = np.concatenate([np.c_[ring, np.full(24, z0)], np.c_[ring, np.full(24, z1)]])
        uv, _ = geom.project(T, f, pts)
        cv2.fillConvexPoly(m, cv2.convexHull(uv.astype(np.float32)).astype(np.int32), 1)
    return m.astype(bool)


def measure_standing_bolt(rgb, joints, xy_guess, bolt):
    """Axis xy of a bolt standing on its head: fit its projected silhouette (shank + head) to the close-up."""
    T, f = geom.wrist_camera(joints), geom.focal("wrist")
    tip = TABLE_Z + bolt[1] + bolt[0]
    uv0, _ = geom.project(T, f, np.array([[xy_guess[0], xy_guess[1], 0.5 * (TABLE_Z + tip)]]))
    got = _blobs(rgb, joints, uv0[0])
    if got is None:
        return None
    obs = got[0].astype(bool)

    def score(x, y):
        mm = _bolt_mask(T, f, x, y, bolt, obs.shape)
        return float((mm & obs).sum()) / (float((mm | obs).sum()) or 1.0)

    ys, xs = np.where(obs)
    c = geom.to_plane(T, f, np.array([[xs.mean(), ys.mean()]], float), 0.5 * (TABLE_Z + tip))[0, :2]
    cur, cs = (float(c[0]), float(c[1])), score(*c)
    for span, step in ((0.02, 0.004), (0.004, 0.001), (0.001, 0.0005)):
        improved = True
        while improved:
            improved = False
            for x in np.arange(cur[0] - span, cur[0] + span + 1e-9, step):
                for y in np.arange(cur[1] - span, cur[1] + span + 1e-9, step):
                    s = score(x, y)
                    if s > cs + 1e-6:
                        cs, cur, improved = s, (float(x), float(y)), True
    return {"xy": list(cur), "iou": cs}


# ------------------------------------------------------------------ plans: lists of (absolute joint target, gripper)
def _steps(qs, g):
    return [(np.asarray(q, float), float(g)) for q in qs]


def _hold(steps, n, g=None):
    q, g0 = steps[-1]
    return [(q, g0 if g is None else g)] * n


def grasp_z(size: int) -> float:
    """Gripperframe height that holds a flat washer by its rim: pads just above the table."""
    thick = WASHERS[size][2]
    return TABLE_Z + PAD_DROP + max(PAD_CLEAR, thick - 0.003)


def plan_pick(q0, xy, size: int, base_z: float = TABLE_Z, yaw: float | None = None):
    yaw = tool_yaw(q0) if yaw is None else yaw
    R = ik.rot_topdown(yaw)
    z = grasp_z(size) + base_z - TABLE_Z
    a = motion.move_to(q0, [xy[0], xy[1], max(LOOK_Z, z + 0.05)], R)
    if a is None:
        return None
    b = motion.cart_path(a[-1], [xy[0], xy[1], z], R)
    if b is None:
        return None
    out = _steps(a, 1.0) + _steps(b, 1.0)
    g = 0.0
    out += _hold(out, SETTLE) + _hold(out, CLOSE_STEPS, g)
    c = motion.cart_path(out[-1][0], [xy[0], xy[1], z + 0.03], R)
    if c is None:
        return None
    return out + _steps(c, g) + _hold(out + _steps(c, g), 3)


def _release_gap(size: int) -> float:
    return RELEASE_GAP if size > 20 else THIN_GAP


def plan_place(q0, xy, bottom_z: float, size: int, slow: float = 0.003, yaw: float | None = None,
               carry_z: float = CARRY_Z):
    """Carry the held washer over xy at carry_z, lower it until its bottom is at bottom_z, open, retreat up."""
    ty = tool_yaw(q0)
    R = ik.rot_topdown(ty if yaw is None else yaw)
    below = grasp_z(size) - TABLE_Z             # gripperframe above the washer bottom while held
    z_rel = bottom_z + below
    p = geom.gripperframe(q0)[:3, 3]
    out = []
    up = motion.cart_path(np.asarray(q0, float), [p[0], p[1], carry_z], ik.rot_topdown(ty))
    if up is None:
        return None
    g = 0.0
    out += _steps(up, g)
    for target, step in (([xy[0], xy[1], carry_z], None), ([xy[0], xy[1], z_rel + 0.03], None),
                         ([xy[0], xy[1], z_rel], slow)):
        seg = (motion.move_to(out[-1][0], target, R) if step is None and target[2] == carry_z and size > 20
               else motion.cart_path(out[-1][0], target, R, **({"step": step} if step else {})))
        if seg is None:
            return None
        out += _steps(seg, g)
    out += _hold(out, SETTLE)
    out += [(out[-1][0], g + (1.0 - g) * (i + 1) / OPEN_STEPS) for i in range(OPEN_STEPS)]   # slow open: no drag
    out += _hold(out, SETTLE)
    r = motion.cart_path(out[-1][0], [xy[0], xy[1], CARRY_Z], R)
    if r is not None:
        out += _steps(r, 1.0)
    return out


def _safe(steps) -> bool:
    return steps is not None and all(inside(q) for q, _ in steps)


LOOK_VARIANTS = ((0.0, 1.0), (0.0, 0.8), (math.pi / 2, 1.0), (-math.pi / 2, 1.0), (math.pi, 1.0))  # (yaw, dist scale)


def plan_bolt_look(q0, xy, bolt):
    """Close-up of a standing bolt's head; turns the wrist / comes closer when the first view leaves the safety box."""
    tip = TABLE_Z + bolt[1] + bolt[0]
    for dyaw, k in LOOK_VARIANTS:
        p, R = look_target(xy, tool_yaw(q0) + dyaw, tip, dist=BOLT_LOOK_DIST * k)
        a = motion.move_to(q0, p, R)
        if a is None:
            continue
        out = _steps(a, 1.0)
        if _safe(out):
            return out + _hold(out, 6)
    return None


# ------------------------------------------------------------------ the skill (policy.phase = "skill")
class _State:
    def __init__(self, episode):
        self.episode, self.attempts = episode, 0
        self.goal, self.washer, self.bolt, self.bolt_xy, self.look_q, self.size = None, None, None, None, None, 33
        self.alts, self.tried = [], []
        self.seat_xy, self.searched = {}, 0
        self.fixes, self.placed_at, self.placed_seats = 0, None, set()
        self.relooks = 0
        self.carry_rest, self.carry_from = [], None


def _state(policy) -> _State:
    st = getattr(policy, "_washer_state", None)
    if st is None or st.episode != policy.episode:
        st = policy._washer_state = _State(policy.episode)
    return st


def _bolt_size(det, text: str = "") -> int:
    m = re.search(r"\bm(16|24|30)\b", text or "")
    if m:
        return int(m.group(1))
    L = det.get("length", 0.0)
    return 16 if L < 0.035 else 24 if L < 0.05 else 30


def _max_attempts(st) -> int:
    return THIN_ATTEMPTS if st.size <= 20 else MAX_ATTEMPTS


def run(policy, goal: dict, obs, joints):
    """Start the washer skill for goal = {part: washer detection, seat: bore_mXX | None, kind: washer, on: ...}."""
    st = _state(policy)
    if st.attempts >= _max_attempts(st):
        policy._say("washer: out of attempts"); policy.phase = "done"; return None
    st.goal, st.washer = goal, dict(goal["part"])
    st.alts, st.tried = [d for d in goal.get("alts", ()) if not any(_same(d, t) for t in st.tried)], []
    if goal.get("seat") is None:
        on = goal.get("on")
        if not isinstance(on, dict):
            return False
        if st.bolt_xy is None or math.hypot(on["xy"][0] - st.bolt["survey"][0], on["xy"][1] - st.bolt["survey"][1]) > 0.05:
            size = _bolt_size(on, (obs.get("instruction") or "").lower())
            st.bolt = {"size": size, "survey": list(on["xy"]), "looks": 0, "alts": list(goal.get("on_alts", ()))}
            st.bolt_xy = None
            return _look_bolt(policy, list(on["xy"]))
    elif goal["seat"] not in st.seat_xy:
        return _look_seat(policy, goal["seat"])
    return _look_washer(policy)


def _look_seat(policy, seat):
    st = _state(policy)
    sx, sy, _yaw, top_z, _floor = seat_pose(policy.fixture, seat)
    p, R = look_target([sx, sy], tool_yaw(policy._last_q()), top_z, dist=SEAT_LOOK_DIST, pixel=SEAT_PIXEL)
    a = motion.move_to(policy._last_q(), p, R)
    if a is None:
        st.seat_xy[seat] = [sx, sy]
        return _look_washer(policy)
    steps = _steps(a, 1.0)
    steps += _hold(steps, 6)
    _queue(policy, steps)
    st.look_q = steps[-1][0]
    policy.skill, policy.phase = _measure_seat, "skill"
    return None


def _measure_seat(policy, obs, joints):
    st = _state(policy)
    st.waits = getattr(st, "waits", 0) + 1
    if np.abs(np.asarray(joints) - st.look_q).max() > (0.002 if st.waits < 12 else 0.01):   # fully settled view
        policy._hold(3); return
    st.waits = 0
    seat = st.goal["seat"]
    sx, sy, *_ = seat_pose(policy.fixture, seat)
    try:
        m = refine_seat(_rgb(obs), joints, seat, tuple(policy.fixture))
    except Exception:       # the measurement must never stop the skill
        m = None
    ok = m is not None and math.hypot(m[0] - sx, m[1] - sy) < MAX_SEAT_FIX
    st.seat_retries = getattr(st, "seat_retries", 0)
    if not ok and st.seat_retries < 2:      # an implausible fit is usually a one-frame glitch: measure again
        st.seat_retries += 1
        policy._hold(8); return
    st.seat_retries = 0
    st.seat_xy[seat] = [float(m[0]), float(m[1])] if ok else [sx, sy]
    st.alts = _seen_here(obs, joints, st) + st.alts
    policy._say(f"washer: {seat} close-up {None if m is None else [round(float(v), 4) for v in m[:2]]} "
                f"(fixture fit {[round(sx, 4), round(sy, 4)]}){'' if ok else ' - using the fit'}")
    if _look_washer(policy) is False:
        policy.phase = "done"


def _look_bolt(policy, xy):
    st = _state(policy)
    steps = plan_bolt_look(policy._last_q(), xy, BOLTS[st.bolt["size"]])
    policy._say(f"washer: standing M{st.bolt['size']} bolt at {[round(v, 3) for v in xy]}; look "
                f"{None if steps is None else len(steps)} steps")
    if steps is None:
        return False
    _queue(policy, steps)
    st.look_q, st.bolt["guess"] = steps[-1][0], xy
    policy.skill, policy.phase = _measure_bolt, "skill"
    return None


BOLT_IOU = 0.7     # silhouette fit of a real standing bolt: 0.85+; a lying part / clutter: ~0.5


def _measure_bolt(policy, obs, joints):
    st = _state(policy)
    if np.abs(np.asarray(joints) - st.look_q).max() > 0.01:
        policy._hold(3); return
    fits = {s_: measure_standing_bolt(_rgb(obs), joints, st.bolt["guess"], BOLTS[s_]) for s_ in BOLTS}
    fits = {s_: m_ for s_, m_ in fits.items() if m_ is not None}
    m = None
    if fits:
        st.bolt["size"] = max(fits, key=lambda s_: fits[s_]["iou"])
        m = fits[st.bolt["size"]]
    st.bolt["looks"] += 1
    policy._say(f"washer: bolt close-up {m and {k: (round(v, 4) if isinstance(v, float) else [round(u, 4) for u in v]) for k, v in m.items()}}")
    if (m is None or m["iou"] < BOLT_IOU) and st.bolt.get("alts"):     # not a standing bolt: try the next part
        nxt = st.bolt["alts"].pop(0)
        st.bolt.update(survey=list(nxt["xy"]), looks=0)
        policy._say("washer: no standing bolt there; trying the next part")
        if _look_bolt(policy, list(nxt["xy"])) is False:
            policy.phase = "done"
        return
    if m is None:
        policy._say("washer: lost the bolt"); policy.phase = "done"; return
    moved = math.hypot(m["xy"][0] - st.bolt["guess"][0], m["xy"][1] - st.bolt["guess"][1])
    if moved > 0.01 and st.bolt["looks"] < 3:            # far off the guess: look again from straight above it
        if _look_bolt(policy, m["xy"]) is False:
            policy.phase = "done"
        return
    st.bolt_xy = m["xy"]
    st.alts = _seen_here(obs, joints, st) + st.alts
    if _look_washer(policy) is False:
        policy.phase = "done"


def _fits(st) -> set:
    """Washer sizes the goal accepts: M33 over every bore, M20 over bore_m16 too; over a bolt, shank clearance."""
    seat = st.goal.get("seat")
    if seat is None:
        return {33} if st.bolt is None or st.bolt["size"] > 16 else {20, 33}
    return {20, 33} if seat == "bore_m16" else {33}


def _look_washer(policy):
    st = _state(policy)
    while _near_bolt(st, st.washer) and st.alts:      # the survey's "washer" was the standing bolt's head
        st.tried.append(st.washer); st.washer = dict(st.alts.pop(0))
    xy = st.washer["xy"]
    q0 = policy._last_q()
    steps = next((s_ for s_ in (plan_look(q0, xy, None if not d else tool_yaw(q0) + d) for d, _k in LOOK_VARIANTS)
                  if _safe(s_)), None)
    policy._say(f"washer: at {[round(v, 3) for v in xy]} -> {st.goal.get('seat') or 'standing bolt'}; look "
                f"{None if steps is None else len(steps)} steps")
    if steps is None:
        return False
    _queue(policy, steps)
    st.look_q = steps[-1][0]
    policy.skill, policy.phase = _measure_and_pick, "skill"
    return None


def _near_bolt(st, d) -> bool:
    return st.bolt_xy is not None and math.hypot(d["xy"][0] - st.bolt_xy[0], d["xy"][1] - st.bolt_xy[1]) < 0.04


def _seen_here(obs, joints, st) -> list[dict]:
    """Washer-sized parts in this close-up that the survey missed (near the arm's shadow / the image edge)."""
    from .perception import detect_parts
    try:
        dets = detect_parts(_rgb(obs), joints, local=True)
    except Exception:
        return []
    old = [o for o in st.tried + st.alts + [st.washer] if not o.get("search")] + ([{"xy": st.bolt_xy}] if st.bolt_xy is not None else [])
    lo = min(WASHERS[s_][0] for s_ in _fits(st)) - 0.012
    new = [d for d in dets if d["length"] > lo and d["length"] < 0.075 and not any(_same(d, o) for o in old)
           and not _near_bolt(st, d)]
    return sorted(new, key=_ringness, reverse=True)


def _measure_and_pick(policy, obs, joints):
    st = _state(policy)
    if np.abs(np.asarray(joints) - st.look_q).max() > 0.01:
        policy._hold(3); return
    m = measure_ring(_rgb(obs), joints, st.washer["xy"])
    policy._say(f"washer: close-up {m and {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}}")
    near = 0.12 if st.washer.get("search") else 0.04       # a blind-spot guess is coarse
    ok = m is not None and m["off"] < near and m["ring"] and m["size"] in _fits(st)
    if not ok and m is not None and m["ring"] and m["size"] in _fits(st) and m["off"] < 0.12 and st.relooks < 2:
        st.relooks += 1         # the matching washer is in view but off the guess: look again centred on it
        st.washer = dict(st.washer, xy=list(m["xy"]))
        policy._say("washer: matching washer off-centre in the close-up; looking again there")
        if _look_washer(policy) is False:
            policy.phase = "done"
        return
    if not ok and st.washer.get("local"):     # not where it was missed / dropped: the full survey finds it
        policy._say("washer: not where it was last seen; surveying again")
        return _to_survey(policy, "survey" if st.attempts < _max_attempts(st) else "done")
    if not ok and len(st.tried) < MAX_TRIES:
        st.alts = _seen_here(obs, joints, st) + st.alts
    if not ok and st.alts and len(st.tried) < MAX_TRIES:
        st.tried.append(st.washer)
        st.washer = dict(st.alts.pop(0))
        policy._say("washer: not the washer close up; trying the next part")
        if _look_washer(policy) is False:
            policy.phase = "done"
        return
    if not ok and st.searched < len(SEARCH_PIXELS):     # the survey's blind spots: under the two fingers
        st.tried.append(st.washer)
        st.washer = _blind_spot(st.searched)
        st.searched += 1
        policy._say(f"washer: searching the survey blind spot at {[round(v, 3) for v in st.washer['xy']]}")
        if _look_washer(policy) is False:
            policy.phase = "done"
        return
    if not ok:      # never carry a part that isn't the washer (a bolt / wrong-size washer on the seat fails both goals)
        policy._say("washer: no matching washer close up; holding"); policy.phase = "done"; return
    if ok:
        st.washer["xy"], st.size = m["xy"], m["size"]
    else:
        st.size = st.goal.get("size", 33) if st.goal.get("size") in WASHERS else 33
    q0 = policy._last_q()
    gap, edge = _fixture_edge(policy.fixture, st.washer["xy"]) if policy.fixture is not None else (np.inf, 0.0)
    if gap < PICK_FIXTURE_MIN:
        policy._say(f"washer: {[round(v, 3) for v in st.washer['xy']]} is against the fixture; no safe pick")
        policy.phase = "done"; return
    y0 = tool_yaw(q0)
    if st.size <= 20:   # thin washer: finger axis along the carry, so the carry's acceleration cannot tip it in the grip
        tgt = st.bolt_xy if st.goal.get("seat") is None else st.seat_xy.get(st.goal["seat"])
        if tgt is not None:
            a_ = math.atan2(tgt[1] - st.washer["xy"][1], tgt[0] - st.washer["xy"][0])
            y0 = min((a_, a_ + math.pi, a_ - math.pi), key=lambda v: abs(math.remainder(v - tool_yaw(q0), 2 * math.pi)))
    y0 += RETRY_YAW[min(st.attempts, len(RETRY_YAW) - 1)]   # a missed pinch repeats at the same chord: turn the rim
    if gap < PICK_FIXTURE_GAP:      # near the block the open fingers go along its face, not into it
        policy._say(f"washer: {gap * 1000:.0f} mm from the fixture; fingers along its face")
        y0 = min((edge, edge + math.pi, edge - math.pi), key=lambda v: abs(math.remainder(v - tool_yaw(q0), 2 * math.pi)))
    steps = next((s_ for s_ in (plan_pick(q0, st.washer["xy"], st.size, yaw=y0 + d)
                                for d, _k in LOOK_VARIANTS if _k == 1.0) if _safe(s_)), None)
    if steps is None:
        policy._say("washer: no pick plan"); policy.phase = "done"; return
    _queue(policy, steps)
    st.attempts += 1
    policy.skill = _check_and_place


def _check_and_place(policy, obs, joints):
    st = _state(policy)
    grip = float(obs["proprio"]["gripper"])
    if not HELD[0] < grip < HELD[1]:
        policy._say(f"washer: grasp missed (gripper {grip:.2f}); attempt {st.attempts}/{_max_attempts(st)}")
        if st.size <= 20 and grip <= HELD[0] and st.attempts < _max_attempts(st) and _look_local(policy, st.washer["xy"]):
            return
        _to_survey(policy, "survey" if st.attempts < _max_attempts(st) else "done")
        return
    seat = st.goal.get("seat")
    if seat is None:
        L, hh, _af, _d = BOLTS[st.bolt["size"]]
        xy, bottom = st.bolt_xy, TABLE_Z + hh + L - OVER_TIP
    else:
        sx, sy, _yaw, top_z, _floor = seat_pose(policy.fixture, seat)
        xy, bottom = st.seat_xy.get(seat, [sx, sy]), top_z + _release_gap(st.size)
    if st.size <= 20:   # the held close-up move hits the block (tcp force stop) or tips the M20 out: carry straight
        policy._say(f"washer: holding M{st.size} (gripper {grip:.2f}); short carry to the target")
        return _place(policy, xy, bottom)
    policy._say(f"washer: holding M{st.size} (gripper {grip:.2f}); close-up of the target before the release")
    look = plan_held_look(policy._last_q(), xy, seat, policy.fixture, st.bolt, st.size, _carry_z(policy, bottom))
    if look is not None:
        _queue(policy, look)
        st.look_q, st.waits, st.pre_tries = look[-1][0], 0, 0
        policy.skill = _pre_release
        return
    _place(policy, xy, bottom)


def plan_held_look(q0, xy, seat, fixture, bolt, size: int = 33, carry_z: float = CARRY_Z):
    """Holding the washer: lift, then the bore (or the standing bolt's tip) close up, so the target is re-measured
    just before the release (the first measurement was made before the pick)."""
    if seat is None:
        L, hh, _af, _d = BOLTS[bolt["size"]]
        z, dist, pixel = TABLE_Z + hh + L, BOLT_LOOK_DIST, None
    else:
        z, dist, pixel = seat_pose(fixture, seat)[3], SEAT_LOOK_DIST, SEAT_PIXEL
    p = geom.gripperframe(q0)[:3, 3]
    thin = size <= 20       # a thin washer tips in the pinch when the wrist turns or the arm swings: straight lines only
    for dyaw, k in LOOK_VARIANTS:
        if thin and dyaw:
            continue
        R = ik.rot_topdown(tool_yaw(q0) + dyaw)
        up = motion.cart_path(np.asarray(q0, float), [p[0], p[1], carry_z], ik.rot_topdown(tool_yaw(q0)))
        if up is None:
            return None
        lp, R = look_target(xy, tool_yaw(q0) + dyaw, z, dist=dist * k, **({"pixel": pixel} if pixel else {}))
        a = motion.cart_path(up[-1], lp, R, step=THIN_STEP) if thin else motion.move_to(up[-1], lp, R)
        if a is None:
            continue
        out = _steps(up, 0.0) + _steps(a, 0.0)
        if _safe(out):
            return out + _hold(out, 6)
    return None


def _pre_release(policy, obs, joints):
    st = _state(policy)
    st.waits += 1
    if np.abs(np.asarray(joints) - st.look_q).max() > (0.002 if st.waits < 12 else 0.01):
        policy._hold(3); return
    seat = st.goal.get("seat")
    if not HELD[0] < float(obs["proprio"]["gripper"]) < HELD[1]:
        policy._say("washer: dropped on the carry; surveying again")
        return _to_survey(policy, "survey" if st.attempts < _max_attempts(st) else "done")
    if seat is None:
        L, hh, _af, _d = BOLTS[st.bolt["size"]]
        bottom = TABLE_Z + hh + L - OVER_TIP
        m = measure_standing_bolt(_rgb(obs), joints, st.bolt_xy, BOLTS[st.bolt["size"]])
        ok = m is not None and m["iou"] >= BOLT_IOU and math.hypot(m["xy"][0] - st.bolt_xy[0], m["xy"][1] - st.bolt_xy[1]) < 0.01
        new = m["xy"] if ok else None
        prior = st.bolt_xy
    else:
        sx, sy, _yaw, top_z, _floor = seat_pose(policy.fixture, seat)
        bottom = top_z + _release_gap(st.size)
        try:
            m = refine_seat(_rgb(obs), joints, seat, tuple(policy.fixture))
        except Exception:
            m = None
        ok = m is not None and math.hypot(m[0] - sx, m[1] - sy) < MAX_SEAT_FIX
        new = [float(m[0]), float(m[1])] if ok else None
        prior = st.seat_xy.get(seat, [sx, sy])
    if new is None and st.pre_tries < 2:
        st.pre_tries += 1
        policy._hold(8); return
    xy = new or prior
    if new is not None:
        if seat is None:
            st.bolt_xy = list(new)
        else:
            st.seat_xy[seat] = list(new)
    policy._say(f"washer: pre-release close-up {None if new is None else [round(v, 4) for v in new]} "
                f"(was {[round(v, 4) for v in prior]})")
    _place(policy, xy, bottom)


def _carry_z(policy, bottom):
    """Gripperframe carry height; a thin washer goes just over the block (or the bolt tip) so it is held for less time."""
    st = _state(policy)
    if st.size > 20:
        return CARRY_Z
    top = max(seat_pose(policy.fixture, s_)[3] for s_ in ("bore_m16", "bore_m24", "bore_m30"))
    return min(CARRY_Z, max(bottom, top) + THIN_CLEAR + grasp_z(st.size) - TABLE_Z)


def _place(policy, xy, bottom):
    st = _state(policy)
    st.placed_at = list(xy)
    q0 = policy._last_q()
    carry = _carry_z(policy, bottom)
    steps = next((s_ for s_ in (plan_place(q0, xy, bottom, st.size, yaw=tool_yaw(q0) + d, carry_z=carry,
                                                       slow=0.003 if st.size > 20 else THIN_SLOW)
                                for d, _k in LOOK_VARIANTS
                                if _k == 1.0 and (st.size > 20 or not d)) if _safe(s_)), None)
    policy._say(f"washer: place M{st.size} at {[round(v, 4) for v in xy]} "
                f"bottom {bottom:.3f}: {None if steps is None else len(steps)} steps")
    if steps is None:
        policy.phase = "done"; return
    if st.size <= 20:
        st.carry_rest = steps
        return _carry_next(policy)
    _queue(policy, steps)
    policy.skill = _finish


def _fixture_edge(fixture, xy):
    """(table-plane distance from xy to the fixture footprint, direction of its nearest edge)."""
    hull = cv2.convexHull(fixture_points(*fixture)[:, :2].astype(np.float32))[:, 0].astype(float)
    p, best = np.asarray(xy[:2], float), (np.inf, 0.0)
    for a, b in zip(hull, np.roll(hull, -1, axis=0)):
        t = np.clip(np.dot(p - a, b - a) / max(np.dot(b - a, b - a), 1e-12), 0.0, 1.0)
        d = float(np.linalg.norm(p - (a + t * (b - a))))
        if d < best[0]:
            best = (d, math.atan2(b[1] - a[1], b[0] - a[0]))
    inside = cv2.pointPolygonTest(hull.astype(np.float32), (float(p[0]), float(p[1])), False) > 0
    return (-best[0] if inside else best[0]), best[1]


def _look_local(policy, xy) -> bool:
    """Lift clear, then a close-up where the thin washer was missed or dropped (it lands within a few cm)."""
    st = _state(policy)
    q0 = policy._last_q()
    p = geom.gripperframe(q0)[:3, 3]
    up = motion.cart_path(np.asarray(q0, float), [p[0], p[1], max(p[2], CARRY_Z)], ik.rot_topdown(tool_yaw(q0)))
    if up is None or not _safe(_steps(up, 1.0)):
        return False
    prev = st.washer
    st.washer = {"xy": [float(xy[0]), float(xy[1])], "search": True, "local": True}
    n = len(policy.queue)
    _queue(policy, _steps(up, 1.0))
    if _look_washer(policy) is False:
        while len(policy.queue) > n:
            policy.queue.pop()
        st.washer = prev
        return False
    policy._say(f"washer: looking again at {[round(v, 3) for v in xy]}")
    return True


def _carry_next(policy, obs=None, joints=None):
    """Queue the M20 carry CARRY_SEG steps at a time; if the grip opens on the way, look for it right there."""
    st = _state(policy)
    p = geom.gripperframe(policy._last_q())[:3, 3]
    near = st.placed_at is not None and math.hypot(p[0] - st.placed_at[0], p[1] - st.placed_at[1]) < CARRY_NEAR
    if obs is not None and not near and not HELD[0] < float(obs["proprio"]["gripper"]) < HELD[1]:
        at = st.carry_from if st.carry_from is not None else p[:2]   # it slipped after the last check that held
        policy._say(f"washer: dropped on the carry between {[round(float(v), 3) for v in at]} and {[round(float(v), 3) for v in p[:2]]}")
        st.carry_rest, st.placed_at, st.carry_from = [], None, None
        if st.attempts < _max_attempts(st) and _look_local(policy, at):
            return
        return _to_survey(policy, "survey" if st.attempts < _max_attempts(st) else "done")
    k = next((i for i, (_q, g) in enumerate(st.carry_rest) if g > 0.0), len(st.carry_rest))
    st.carry_from = [float(p[0]), float(p[1])] if obs is not None else None
    if k > CARRY_SEG and not near:
        _queue(policy, st.carry_rest[:CARRY_SEG])
        st.carry_rest = st.carry_rest[CARRY_SEG:]
        policy.skill = _carry_next
        return
    _queue(policy, st.carry_rest)
    st.carry_rest = []
    policy.skill = _finish


def _finish(policy, obs, joints):
    st = _state(policy)
    seat = st.goal.get("seat")
    if seat is not None and st.fixes < MAX_FIXES and st.placed_at is not None:
        sx, sy, _yaw, top_z, _floor = seat_pose(policy.fixture, seat)
        p, R = look_target(st.placed_at, tool_yaw(policy._last_q()), top_z, dist=SEAT_LOOK_DIST, pixel=SEAT_PIXEL)
        a = motion.move_to(policy._last_q(), p, R)
        steps = None if a is None else _steps(a, 1.0)
        if _safe(steps):
            steps += _hold(steps, 6)
            _queue(policy, steps)
            st.look_q, st.waits = steps[-1][0], 0
            policy.skill = _verify
            return
    if seat is None and st.size <= 20 and st.bolt_xy is not None and st.fixes < MAX_FIXES and st.placed_at is not None:
        q0 = policy._last_q()
        steps = next((s_ for s_ in (plan_look(q0, st.bolt_xy, None if not d else tool_yaw(q0) + d)
                                    for d, _k in LOOK_VARIANTS) if _safe(s_)), None)
        if steps is not None:
            _queue(policy, steps)
            st.look_q, st.waits = steps[-1][0], 0
            policy.skill = _verify_bolt
            return
    _done_placing(policy)


def _verify_bolt(policy, obs, joints):
    """Close-up of the bolt after the release: a washer lying on the table beside it slid off; pick it up again."""
    from .perception import detect_parts
    st = _state(policy)
    st.waits += 1
    if np.abs(np.asarray(joints) - st.look_q).max() > (0.002 if st.waits < 12 else 0.01):
        policy._hold(3); return
    try:
        dets = detect_parts(_rgb(obs), joints, local=True)
    except Exception:
        dets = []
    od = WASHERS[st.size][0]
    off = [d for d in dets if abs(d["length"] - od) < 0.012
           and math.hypot(d["xy"][0] - st.bolt_xy[0], d["xy"][1] - st.bolt_xy[1]) > BOLT_MISS]
    policy._say(f"washer: bolt check, {len(off)} washer-sized part(s) off the bolt")
    if not off:
        return _done_placing(policy)
    d = min(off, key=lambda d: math.hypot(d["xy"][0] - st.bolt_xy[0], d["xy"][1] - st.bolt_xy[1]))
    st.fixes += 1
    st.placed_at, st.alts = None, []
    st.washer = {"xy": [float(d["xy"][0]), float(d["xy"][1])], "search": True, "local": True}
    policy._say(f"washer: slid off the bolt to {[round(v, 3) for v in st.washer['xy']]}; picking it again")
    if _look_washer(policy) is False:
        _done_placing(policy)


def _verify(policy, obs, joints):
    """Close-up of the placed washer: if it landed more than FIX_TOL off the bore, pick it up and place it again
    (the release shift does not repeat, so the same target is used)."""
    st = _state(policy)
    st.waits += 1
    if np.abs(np.asarray(joints) - st.look_q).max() > (0.002 if st.waits < 12 else 0.01):
        policy._hold(3); return
    seat = st.goal["seat"]
    _sx, _sy, _yaw, top_z, _floor = seat_pose(policy.fixture, seat)
    m = measure_ring(_rgb(obs), joints, st.placed_at, z0=top_z)
    tgt = st.placed_at
    seen = m is not None and m["off"] < 0.03 and abs(m["od"] - WASHERS[st.size][0]) < 0.008   # bore shows through
    err = None if not seen else (m["xy"][0] - tgt[0], m["xy"][1] - tgt[1])
    policy._say(f"washer: placed check {None if m is None else [round(v, 4) for v in m['xy']]} vs {[round(v, 4) for v in tgt]}"
                f" err {None if err is None else round(1000 * math.hypot(*err), 1)} mm"
                f" (od {None if m is None else round(m['od'], 4)}, off {None if m is None else round(m['off'], 4)})")
    if err is None and st.attempts < _max_attempts(st):
        policy._say(f"washer: not over {seat} after the place; surveying again")   # dropped on the carry
        st.placed_at = None
        return _to_survey(policy)
    if err is None or math.hypot(*err) < FIX_TOL:
        return _done_placing(policy)
    st.fixes += 1
    steps = plan_pick(policy._last_q(), m["xy"], st.size, base_z=top_z)
    if not _safe(steps):
        return _done_placing(policy)
    _queue(policy, steps)
    policy.skill = _check_and_place


def _done_placing(policy):
    st = _state(policy)
    if st.goal is not None:
        st.placed_seats.add(st.goal.get("seat"))
    if getattr(policy, "n_goals", None):
        policy.placed += 1
        _to_survey(policy)
    else:
        policy.phase = "done"
