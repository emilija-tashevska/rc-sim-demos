"""bolt_and_nut_to_fixture: the smaller bolt head-up into its bore, the nut flats-aligned into its hex pocket.
The larger bolt is a decoy and is never touched."""
from __future__ import annotations

import math

import numpy as np
from rc_engine.embodiment import HOME_Q
from rc_engine.tasks.tabletop import SPAWN_X, SPAWN_Y

from .arm import DT, PAD_OFFSET, Arm, expmap, rot_topdown, rotvec, wrap
from .tray import CARRY_Z, TABLE_PAD_CLEAR, _yaw_choice, lowest_tip_z

GRASP_TOWARD_HEAD = 0.5  # grasp point from the bolt's centre of mass toward its bearing face (0..1)
_LAST_BOLT_INSERTION_Q: np.ndarray | None = None
LAY_TILT = math.radians(65)
LAY_PRECLOSE = 0.3  # gripper command while reaching a standing bolt (1 = fully open, 140 mm)
NUT_PRECLOSE = 0.47
TOPPLE_BELOW_TOP = 0.004  # sweep this far below the top, so a squat part tips instead of sliding
NUT_TOPPLE_BELOW_TOP = -0.042  # closed fingers reach ~4 cm below the open-pad height: aim this 'above' an on-edge nut
FIX_CARRY_Z = 0.32  # gripperframe height for transfers over the fixture block (top at ~0.115)


def _pose(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def _grip_pose(arm: Arm) -> np.ndarray:
    p, R = arm.fk(arm.target)
    return _pose(R, p)


def _rot_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking unit vector a to unit vector b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


def _yaw_R(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _pick_topdown(env, arm: Arm, name: str, yaw: float, xy: np.ndarray) -> bool:
    rot = rot_topdown(yaw)
    zmin = lowest_tip_z(arm, xy, rot)
    if zmin is None:
        return False
    if arm.v3 and name == "small_bolt":
        arm.hold(8, gripper=0.4)
    elif arm.v3 and env.task.part(name).part.shape == "nut":
        arm.hold(8, gripper=NUT_PRECLOSE)
    ok = arm.cart_move(np.array([*xy, CARRY_Z]), rot, speed=0.8)
    if not arm.v3 and arm.gripper < 1.0:
        arm.hold(8, gripper=1.0)
    ok = ok and arm.recovery_miss(xy, zmin + TABLE_PAD_CLEAR, rot)
    ok = ok and arm.cart_move(np.array([*xy, zmin + TABLE_PAD_CLEAR]), rot, speed=0.3)
    if not ok:
        return False
    arm.hold(12, gripper=0.0)
    if name not in env._contact_parts():
        return False
    arm.held_part = name
    carry_z = FIX_CARRY_Z
    if arm.v3:
        carry_z = max(carry_z, arm.required_transfer_z(rot, name))
    return arm.cart_move(np.array([*xy, carry_z]), rot, speed=0.3) and name in env._contact_parts()


def _pick_topdown_candidates(env, arm: Arm, name: str, candidates) -> bool:
    for yaw, xy in candidates:
        if _pick_topdown(env, arm, name, yaw, xy):
            return True
        contacts = env._contact_parts()
        if arm.held_part == name or name in contacts or "large_bolt" in contacts or env.protective_stop is not None:
            return False
        if arm.gripper < 1.0:
            arm.hold(8, gripper=1.0)
        p, rot = arm.fk(arm.target)
        if p[2] < CARRY_Z - 0.01:
            if not arm.cart_move(np.array([p[0], p[1], CARRY_Z]), rot, speed=0.3):
                return False
    return False


def _bolt_head_up_plan(arm: Arm, seat, T_gb: np.ndarray, Rb0: np.ndarray,
                       tip_local: np.ndarray, previous_q: np.ndarray | None = None):
    Rb = _rot_between(Rb0[:, 0], np.array([0, 0, 1.0])) @ Rb0
    current_q = arm.target
    home_q = np.asarray(HOME_Q, dtype=float)
    last_q = previous_q if previous_q is not None else _LAST_BOLT_INSERTION_Q
    candidates = []

    def unique_seeds(seeds):
        result = []
        for seed in seeds:
            if seed is None:
                continue
            q = np.asarray(seed, dtype=float)
            if not any(np.allclose(q, old, atol=1e-5) for old in result):
                result.append(q)
        return result

    def valid_ik(pos, rot, seeds):
        found = []
        for seed in unique_seeds(seeds):
            q = arm.ik(pos, rot, seed, iters=400)
            if q is None or arm.collisions(q):
                continue
            if not any(np.allclose(q, old, atol=1e-5) for old in found):
                found.append(q)
        return found

    def transfer_path_clear(high):
        p0, r0 = arm.fk(arm.target)
        q_start = arm.target

        def checked_waypoints(pos, rot, seed):
            waypoints = arm.cart_waypoints(pos, rot, speed=0.5, turn=0.5, check=True, q_start=seed)
            if waypoints is None:
                return None
            for q in waypoints:
                arm.fk(q)
                if arm.env._box.check(arm.ik_data) is not None:
                    return None
            return waypoints

        if (arm.held_part is None or np.linalg.norm(high[:2, 3] - p0[:2]) < 1e-5
                or not arm._segment_over_fixture(p0[:2], high[:2, 3])):
            return checked_waypoints(high[:3, 3], high[:3, :3], q_start) is not None

        rv = rotvec(r0.T @ high[:3, :3])
        n = max(1, math.ceil(float(np.linalg.norm(rv)) / (0.5 * DT)))
        required_z = max(
            arm.required_transfer_z(r0 @ expmap(rv * (i / n)), arm.held_part, 0.10)
            for i in range(n + 1)
        )
        travel_z = max(float(p0[2]), float(high[2, 3]), required_z)
        vertical = checked_waypoints(np.array([p0[0], p0[1], travel_z]), r0, q_start)
        if vertical is None:
            return False
        horizontal = checked_waypoints(
            np.array([high[0, 3], high[1, 3], travel_z]), high[:3, :3], vertical[-1]
        )
        if horizontal is None:
            return False
        return checked_waypoints(high[:3, 3], high[:3, :3], horizontal[-1]) is not None

    for turn in np.linspace(-math.pi, math.pi, 24, endpoint=False):
        Rbt = _yaw_R(turn) @ Rb
        tip_off = Rbt @ tip_local[:3]
        poses = []
        for tip_z in (seat.top_z + 0.06, seat.top_z + 0.01, seat.top_z - 0.012):
            pos = np.array([seat.xy[0], seat.xy[1], tip_z]) - tip_off
            poses.append(_pose(Rbt, pos) @ np.linalg.inv(T_gb))
        high = poses[0].copy()
        high[2, 3] = max(high[2, 3], FIX_CARRY_Z)
        insertion_qs = valid_ik(
            poses[-1][:3, 3], poses[-1][:3, :3], (current_q, home_q, last_q)
        )
        for q in insertion_qs:
            high_qs = valid_ik(
                high[:3, 3], high[:3, :3], (q, current_q, home_q, last_q)
            )
            if not high_qs:
                continue
            cost = float(np.abs(q - current_q).sum())
            candidates.append((cost, len(candidates), poses, q, high))
            last_q = q

    for cost, _, poses, q, high in sorted(candidates, key=lambda candidate: (candidate[0], candidate[1])):
        if arm.v3 and not transfer_path_clear(high):
            continue
        return cost, poses, q
    return None


def _pick_bolt_topdown(env, arm: Arm, name: str, seat, allow_unreachable: bool = False) -> tuple[bool, bool]:
    pts = env.bolt_points(name)
    axis = pts["axis"]
    if abs(axis[2]) > 0.5:
        return False, False
    _, r0 = arm.fk(arm.target)
    head0 = math.atan2(r0[1, 1], r0[0, 1])
    yaw = _yaw_choice(math.atan2(axis[1], axis[0]) + math.pi / 2, head0)
    part = env.task.part(name).part
    com = pts["centre"] + axis * float(part.com[0])
    pb, Rb0 = env.part_pose(name)
    T_b = _pose(Rb0, pb)
    tip_local = np.linalg.inv(T_b) @ np.array([*pts["tip"], 1.0])
    candidates = []
    for fraction in (GRASP_TOWARD_HEAD, 0.25, 0.75):
        grasp = com + (pts["under_head"] - com) * fraction
        candidates.extend(((yaw, grasp[:2]), (yaw + math.pi, grasp[:2])))
    reachable, physical = [], []
    for index, (candidate_yaw, xy) in enumerate(candidates):
        rot = rot_topdown(candidate_yaw)
        zmin = lowest_tip_z(arm, xy, rot)
        if zmin is None:
            continue
        grasp_pose = _pose(rot, np.array([xy[0], xy[1], zmin + TABLE_PAD_CLEAR]))
        grasp_qs = []
        for seed in (arm.target, np.asarray(HOME_Q, dtype=float)):
            q = arm.ik(grasp_pose[:3, 3], rot, seed, iters=400)
            if q is not None and not arm.collisions(q):
                grasp_qs.append(q)
        if not grasp_qs:
            continue
        grasp_cost = min(float(np.abs(q - arm.target).sum()) for q in grasp_qs)
        physical.append((grasp_cost, index, candidate_yaw, xy))
        T_gb = np.linalg.inv(grasp_pose) @ T_b
        plan = _bolt_head_up_plan(arm, seat, T_gb, Rb0, tip_local)
        if plan is not None:
            reachable.append((plan[0], index, candidate_yaw, xy))
    if reachable:
        reachable.sort(key=lambda item: item[1])
        return _pick_topdown_candidates(
            env, arm, name, [(candidate_yaw, xy) for _, _, candidate_yaw, xy in reachable]
        ), False
    if allow_unreachable and physical:
        physical.sort(key=lambda item: (item[0], item[1]))
        picked = _pick_topdown_candidates(
            env, arm, name, [(candidate_yaw, xy) for _, _, candidate_yaw, xy in physical]
        )
        return picked, picked
    return False, False


def _parts_touch(env, first: str, second: str) -> bool:
    bodies = {int(env.part_body[first]), int(env.part_body[second])}
    body_ids = env.model.geom_bodyid
    return any(
        {int(body_ids[int(c.geom1)]), int(body_ids[int(c.geom2)])} == bodies
        for c in env.data.contact[:env.data.ncon]
    )


def _free_bolt_drop_xy(env, arm: Arm, name: str) -> np.ndarray | None:
    home_xy = arm.fk(np.asarray(HOME_Q, dtype=float))[0][:2]
    obstacles = []
    for other in env.part_body:
        if other == name:
            continue
        pos, _ = env.part_pose(other)
        clearance = 0.12 if other == "large_bolt" else 0.09
        obstacles.append((pos[:2], clearance))
    candidates = []
    for x in np.arange(SPAWN_X[0] + 0.05, SPAWN_X[1] - 0.05, 0.04):
        for y in np.arange(SPAWN_Y[0] + 0.05, SPAWN_Y[1] - 0.05, 0.04):
            xy = np.array([x, y])
            if env.fixture_pose.distance(xy) < 0.10:
                continue
            if any(float(np.linalg.norm(xy - pos)) < clearance for pos, clearance in obstacles):
                continue
            candidates.append(xy)
    if not candidates:
        return None
    return min(candidates, key=lambda xy: (float(np.linalg.norm(xy - home_xy)), tuple(xy)))


def _flip_bolt_for_regrasp(env, arm: Arm, name: str, flat_pose: tuple[np.ndarray, np.ndarray]) -> bool:
    if not arm.v3 or "large_bolt" in env._contact_parts():
        return False
    flat_pos, flat_rot = flat_pose
    drop_xy = _free_bolt_drop_xy(env, arm, name)
    if drop_xy is None:
        return False
    current_pos, current_rot = env.part_pose(name)
    grip = _grip_pose(arm)
    T_gb = np.linalg.inv(grip) @ _pose(current_rot, current_pos)
    drop_rot = _yaw_R(math.pi) @ flat_rot
    drop_part = _pose(drop_rot, np.array([drop_xy[0], drop_xy[1], flat_pos[2]]))
    drop_grip = drop_part @ np.linalg.inv(T_gb)
    high = drop_grip.copy()
    high[2, 3] = max(
        float(drop_grip[2, 3]) + 0.10,
        FIX_CARRY_Z,
        arm.required_transfer_z(drop_rot, name, 0.10),
    )
    original_on_step = arm.on_step

    class UnsafeFlip(Exception):
        pass

    def monitor(action, result):
        if original_on_step is not None:
            original_on_step(action, result)
        if "large_bolt" in env._contact_parts() or _parts_touch(env, name, "large_bolt"):
            raise UnsafeFlip

    arm.on_step = monitor
    try:
        if not arm.cart_transfer(high[:3, 3], high[:3, :3], speed=0.3, turn=0.5, clearance=0.10):
            return False
        if not arm.cart_move(drop_grip[:3, 3], drop_grip[:3, :3], speed=0.15, turn=0.5, check=True):
            return False
        arm.hold(12, gripper=1.0)
        arm.held_part = None
        arm.hold(8)
        landed_pos, _ = env.part_pose(name)
        axis = env.bolt_points(name)["axis"]
        if (
            env.protective_stop is not None
            or np.linalg.norm(landed_pos[:2] - drop_xy) > 0.04
            or abs(float(landed_pos[2]) - float(flat_pos[2])) > 0.02
            or abs(float(axis[2])) > 0.20
            or env.fixture_pose.distance(landed_pos[:2]) < 0.10
            or _parts_touch(env, name, "large_bolt")
        ):
            return False
        retreat = drop_grip[:3, 3].copy()
        retreat[2] = high[2, 3]
        if not arm.cart_move(retreat, drop_grip[:3, :3], speed=0.15, turn=0.5, check=True):
            return False
        return env.protective_stop is None
    except UnsafeFlip:
        return False
    finally:
        arm.on_step = original_on_step


def grasp_reachable(env, arm: Arm, name: str) -> bool:
    part = env.task.part(name).part
    p, R = env.part_pose(name)
    if part.shape == "nut":
        _, r0 = arm.fk(arm.target)
        head0 = math.atan2(r0[1, 1], r0[0, 1])
        yaw = _yaw_choice(math.atan2(R[1, 0], R[0, 0]), head0)
        rot = rot_topdown(yaw)
        zmin = lowest_tip_z(arm, p[:2], rot)
        if zmin is None:
            return False
        q = arm.ik(np.array([*p[:2], zmin + TABLE_PAD_CLEAR]), rot, arm.target)
        return (q is not None and not arm.collisions(q)
                and arm.gripper_reaches_part_surface(name))

    pts = env.bolt_points(name)
    if abs(pts["axis"][2]) > 0.5:
        up, low = (pts["tip"], pts["head"]) if pts["tip"][2] > pts["head"][2] else (pts["head"], pts["tip"])
        d = (low - up) / np.linalg.norm(low - up)
        gxy = (up + d * (0.015 / max(-d[2], 0.3)))[:2]
        pad_z = float(up[2]) - 0.015
        _, r0 = arm.fk(arm.target)
        head0 = math.atan2(r0[1, 1], r0[0, 1])
        for yaw0 in np.linspace(0, math.pi, 8, endpoint=False):
            rot = rot_topdown(_yaw_choice(head0 + yaw0, head0))
            zmin = lowest_tip_z(arm, gxy, rot)
            q = (arm.ik(np.array([*gxy, max(pad_z + PAD_OFFSET, zmin + TABLE_PAD_CLEAR)]),
                        rot, arm.target, iters=400) if zmin is not None else None)
            if q is not None and not arm.collisions(q) and arm.gripper_reaches_part_surface(name):
                return True
        return False

    axis = pts["axis"]
    _, r0 = arm.fk(arm.target)
    head0 = math.atan2(r0[1, 1], r0[0, 1])
    yaw = _yaw_choice(math.atan2(axis[1], axis[0]) + math.pi / 2, head0)
    com = pts["centre"] + axis * float(part.com[0])
    grasp = com + (pts["under_head"] - com) * GRASP_TOWARD_HEAD
    rot = rot_topdown(yaw)
    zmin = lowest_tip_z(arm, grasp[:2], rot)
    if zmin is None:
        return False
    q = arm.ik(np.array([*grasp[:2], zmin + TABLE_PAD_CLEAR]), rot, arm.target, iters=400)
    return (q is not None and not arm.collisions(q)
            and arm.gripper_reaches_part_surface(name))


def topple(env, arm: Arm, name: str, height: float, at: np.ndarray | None = None,
           prefer: np.ndarray | None = None, axial: bool = False, below_top: float = TOPPLE_BELOW_TOP) -> bool:
    """Knock a standing bolt or an on-edge nut flat: closed fingers sweep through its top (at `at`, default its
    centre), preferably along `prefer` (default away from the fixture), along the first heading whose start pose
    is collision-free."""
    p, _ = env.part_pose(name)
    if at is not None:
        p = np.array([at[0], at[1], p[2]])
    if prefer is None:
        block = np.mean([st.xy for k, st in env.seats.items() if k != "tray"], axis=0)
        prefer = p[:2] - block
    away = np.asarray(prefer[:2], dtype=float)
    away = away / (np.linalg.norm(away) + 1e-9)
    _, r0 = arm.fk(arm.target)
    head0 = math.atan2(r0[1, 1], r0[0, 1])
    z = max(height - below_top, 0.035) + PAD_OFFSET
    dirs = [np.array([math.cos(t), math.sin(t)]) for t in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
    if axial:  # an on-edge disc rolls unless pushed across its faces
        dirs = [d for d in dirs if abs(float(d @ away)) > math.cos(math.radians(31))]
    dirs.sort(key=lambda d: -float(d @ away))
    for d in dirs:
        rot = rot_topdown(_yaw_choice(math.atan2(d[1], d[0]), head0))
        start, end = p[:2] - d * 0.07, p[:2] + d * 0.06
        q = arm.ik(np.array([*start, z]), rot, arm.target, iters=400)
        if q is None or arm.collisions(q):
            continue
        q2 = arm.ik(np.array([*end, z]), rot, q, iters=400)
        if q2 is None or arm.collisions(q2):
            continue
        ok = arm.cart_move(np.array([*start, CARRY_Z]), rot, speed=0.8)
        arm.hold(6, gripper=0.0)
        ok = ok and arm.cart_move(np.array([*start, z]), rot, speed=0.3)
        ok = ok and arm.cart_move(np.array([*end, z]), rot, speed=0.15)
        ok = ok and arm.cart_move(np.array([*end, CARRY_Z]), rot, speed=0.4)
        arm.hold(15, gripper=1.0)
        return ok
    return False


def _sweep_leaning_flat(env, arm: Arm, name: str) -> bool:
    pts = env.bolt_points(name)
    up, low = (pts["tip"], pts["head"]) if pts["tip"][2] > pts["head"][2] else (pts["head"], pts["tip"])
    centre, _ = env.part_pose(name)
    lean = up[:2] - low[:2]
    lean /= np.linalg.norm(lean) + 1e-9
    perp = np.array([-lean[1], lean[0]])
    obstacles = []
    for other in env.part_body:
        if other != name:
            p, _ = env.part_pose(other)
            obstacles.append(p[:2])

    def clearance(d):
        target = centre[:2] + d * 0.08
        block = env.fixture_pose.distance(target)
        parts = min((float(np.linalg.norm(target - p)) - 0.05 for p in obstacles), default=1.0)
        return min(block, parts)

    sweep = max((perp, -perp), key=clearance)
    xy = centre[:2]
    rot = rot_topdown(math.atan2(sweep[1], sweep[0]))
    zmin = lowest_tip_z(arm, xy, rot)
    if zmin is None:
        return False
    z = max(float(up[2]) + PAD_OFFSET, float(zmin) + TABLE_PAD_CLEAR)
    start, end = xy - sweep * 0.07, xy + sweep * 0.06
    arm.hold(8, gripper=0.4)
    fixture_body = int(env.model.body("fixture").id)
    original_on_step = arm.on_step

    class UnsafeSweep(Exception):
        pass

    def touches_fixture():
        robot_geoms = env._robot_geom
        body_ids = env.model.geom_bodyid
        return any(
            (robot_geoms[int(c.geom1)] and int(body_ids[int(c.geom2)]) == fixture_body)
            or (robot_geoms[int(c.geom2)] and int(body_ids[int(c.geom1)]) == fixture_body)
            for c in env.data.contact[:env.data.ncon]
        )

    def monitor(action, result):
        if original_on_step is not None:
            original_on_step(action, result)
        if "large_bolt" in env._contact_parts() or touches_fixture():
            raise UnsafeSweep

    arm.on_step = monitor
    try:
        if not arm.cart_move(np.array([*start, max(0.24, z)]), rot, speed=0.15):
            return False
        arm.hold(6, gripper=0.0)
        if not arm.cart_move(np.array([*start, z]), rot, speed=0.10):
            return False
        if not arm.cart_move(np.array([*end, z]), rot, speed=0.10):
            return False
        if not arm.cart_move(np.array([*end, max(0.24, z)]), rot, speed=0.15):
            return False
    except UnsafeSweep:
        return False
    finally:
        arm.on_step = original_on_step
    if env.protective_stop is not None:
        return False
    arm.hold(8, gripper=1.0)
    return True


def lay_down(env, arm: Arm, name: str) -> bool:
    """Lay a standing/leaning bolt flat: grasp its upper end top-down, lift, tilt it LAY_TILT about the axis the
    fingers hold rigidly, lower until its low end is ~1 cm above the table and let go."""
    pts = env.bolt_points(name)
    up, low = (pts["tip"], pts["head"]) if pts["tip"][2] > pts["head"][2] else (pts["head"], pts["tip"])
    d = (low - up) / np.linalg.norm(low - up)
    _, r0 = arm.fk(arm.target)
    head0 = math.atan2(r0[1, 1], r0[0, 1])
    pad_z = float(up[2]) - 0.015
    gxy = (up + d * (0.015 / max(-d[2], 0.3)))[:2]  # the shank's xy at pad height (it may lean)
    # Such bolts usually lean on the fixture block: pre-close the fingers so they fit beside it.
    arm.hold(12, gripper=0.4 if arm.v3 else LAY_PRECLOSE)
    if not arm.cart_move(np.array([*gxy, CARRY_Z]), rot_topdown(head0), speed=0.8):
        return False
    best = None
    for yaw in np.linspace(0, math.pi, 8, endpoint=False):
        r = rot_topdown(_yaw_choice(head0 + yaw, head0))
        zm = lowest_tip_z(arm, gxy, r)
        if zm is not None and (best is None or zm < best[0] - 1e-3):
            best = (zm, r)
    if best is None:
        return False
    zmin, rot = best
    z = max(pad_z + PAD_OFFSET, zmin + TABLE_PAD_CLEAR)
    ok = arm.cart_move(np.array([*gxy, CARRY_Z]), rot, speed=0.8)
    ok = ok and arm.recovery_miss(gxy, z, rot)
    ok = ok and arm.cart_move(np.array([*gxy, z]), rot, speed=0.3)
    if not ok:
        return False
    arm.hold(12, gripper=0.0)
    if not arm.cart_move(np.array([*gxy, z + 0.08]), rot, speed=0.3) or name not in env._contact_parts():
        return False
    arm.held_part = name
    pb, Rbm = env.part_pose(name)
    G = _grip_pose(arm)
    T_gb = np.linalg.inv(G) @ _pose(Rbm, pb)
    now = env.bolt_points(name)
    ends_local = [np.linalg.inv(_pose(Rbm, pb)) @ np.array([*now[k], 1.0]) for k in ("tip", "head")]
    for sign in (1.0, -1.0):
        R_t = _axis_R(G[:3, 0], sign * LAY_TILT) @ G[:3, :3]
        Gt = _pose(R_t, G[:3, 3])
        Tb = Gt @ T_gb
        lowest = min(float((Tb @ e)[2]) for e in ends_local)
        Gt[2, 3] += 0.012 - lowest
        q = arm.ik(Gt[:3, 3], Gt[:3, :3], arm.target, iters=400)
        if q is None or arm.collisions(q):
            continue
        mid = Gt.copy()
        mid[2, 3] += 0.06
        if not (arm.cart_move(mid[:3, 3], mid[:3, :3], speed=0.4, turn=0.6)
                and arm.cart_move(Gt[:3, 3], Gt[:3, :3], speed=0.1)):
            return False
        arm.hold(10, gripper=1.0)
        arm.held_part = None
        ok = arm.cart_move(mid[:3, 3], mid[:3, :3], speed=0.3)
        ok = ok and arm.cart_move(np.array([*Gt[:2, 3], CARRY_Z]), rot, speed=0.5, turn=0.8)
        arm.hold(15)
        return ok
    return False


def _axis_R(axis: np.ndarray, ang: float) -> np.ndarray:
    a = axis / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def place_nut(env, arm: Arm, name: str, seat_id: str) -> bool:
    seat = env.seats[seat_id]
    part = next(t for t in env.task.parts if t.name == name).part
    p, R = env.part_pose(name)
    if abs(R[2, 2]) < math.cos(math.radians(20)):
        block = np.mean([st.xy for k, st in env.seats.items() if k != "tray"], axis=0)
        ax = R[:2, 2] / (np.linalg.norm(R[:2, 2]) + 1e-9)
        ax = ax if float(ax @ (p[:2] - block)) >= 0 else -ax
        if not topple(env, arm, name, float(p[2]) + 0.5 * part.across_flats, prefer=ax, axial=True,
                      below_top=NUT_TOPPLE_BELOW_TOP):
            return False
        p, R = env.part_pose(name)
        if abs(R[2, 2]) < math.cos(math.radians(20)):
            return False
    _, r0 = arm.fk(arm.target)
    head0 = math.atan2(r0[1, 1], r0[0, 1])
    body_yaw = math.atan2(R[1, 0], R[0, 0])  # flats face body ±x: close the fingers along it
    yaw = _yaw_choice(body_yaw, head0)
    if not _pick_topdown_candidates(env, arm, name, ((yaw, p[:2]), (yaw + math.pi, p[:2]))):
        return False
    # Rigid in hand: carry so that the nut's pose matches the seated pose, up to the hex's 60° symmetry.
    pn, Rn = env.part_pose(name)
    T_gb = np.linalg.inv(_grip_pose(arm)) @ _pose(Rn, pn)
    cur = math.atan2(Rn[1, 0], Rn[0, 0])
    want = seat.flat_normal_yaw - math.pi / 2 + math.pi / 6
    d = (want - cur + math.pi / 6) % (math.pi / 3) - math.pi / 6
    Rb = _yaw_R(d) @ Rn
    Rb = _rot_between(Rb[:, 2] * np.sign(Rb[2, 2]), np.array([0, 0, 1.0])) @ Rb  # level it
    for index, (z_bottom, speed) in enumerate(
            ((seat.top_z + 0.10, 0.8), (seat.top_z + 0.012, 0.25), (seat.top_z + 0.004, 0.05))):
        Tg = _pose(Rb, np.array([seat.xy[0], seat.xy[1], z_bottom + 0.5 * part.thickness])) @ np.linalg.inv(T_gb)
        move = arm.cart_transfer if arm.v3 and index == 0 else arm.cart_move
        if not move(Tg[:3, 3], Tg[:3, :3], speed=speed):
            return False
    arm.hold(10, gripper=1.0)
    arm.held_part = None
    g = _grip_pose(arm)
    return arm.cart_move(g[:3, 3] + np.array([0, 0, 0.12]), g[:3, :3], speed=0.3)


def place_bolt(env, arm: Arm, name: str, seat_id: str, _allow_flip: bool = True) -> bool:
    """Grasp the lying bolt across its shank near the head, turn the tool so the bolt hangs head-up,
    put its tip ~1 cm into the bore and let it slide down until the head seats."""
    global _LAST_BOLT_INSERTION_Q
    seat = env.seats[seat_id]
    pts = env.bolt_points(name)
    axis = pts["axis"]
    if abs(axis[2]) > 0.5:
        if arm.v3 and abs(axis[2]) < math.cos(math.radians(10)):
            if not _sweep_leaning_flat(env, arm, name):
                return False
            pts = env.bolt_points(name)
            axis = pts["axis"]
    if abs(axis[2]) > 0.5:
        # Standing or leaning: push its upper end over in the direction it leans; else lift and lay it down.
        up, low = (pts["tip"], pts["head"]) if pts["tip"][2] > pts["head"][2] else (pts["head"], pts["tip"])
        lean = up[:2] - low[:2]
        if np.linalg.norm(lean) < 0.005:
            lean = None
        topple(env, arm, name, float(up[2]), at=up[:2], prefer=lean)
        pts = env.bolt_points(name)
        if abs(pts["axis"][2]) > 0.5 and not lay_down(env, arm, name):
            return False
        pts = env.bolt_points(name)
        axis = pts["axis"]
        if abs(axis[2]) > 0.5:
            return False
    flat_pose = env.part_pose(name)
    picked, flip_required = _pick_bolt_topdown(
        env, arm, name, seat, allow_unreachable=_allow_flip
    )
    if not picked or name not in env._contact_parts():
        return False
    if flip_required:
        if not _flip_bolt_for_regrasp(env, arm, name, flat_pose):
            return False
        return place_bolt(env, arm, name, seat_id, _allow_flip=False)
    pb, Rb0 = env.part_pose(name)
    T_gb = np.linalg.inv(_grip_pose(arm)) @ _pose(Rb0, pb)
    tip_local = np.linalg.inv(_pose(Rb0, pb)) @ np.array([*env.bolt_points(name)["tip"], 1.0])
    best = _bolt_head_up_plan(arm, seat, T_gb, Rb0, tip_local)
    if best is None:
        if _allow_flip and _flip_bolt_for_regrasp(env, arm, name, flat_pose):
            return place_bolt(env, arm, name, seat_id, _allow_flip=False)
        return False
    poses = best[1]
    high = poses[0].copy()
    high[2, 3] = max(high[2, 3], FIX_CARRY_Z)
    move = arm.cart_transfer if arm.v3 else arm.cart_move
    if not move(high[:3, 3], high[:3, :3], speed=0.5, turn=0.5):
        return False
    seat_tcp_xy = high[:2, 3].copy()
    if arm.v3:
        for _ in range(2):
            arm.hold(3)
            pb, Rbm = env.part_pose(name)
            T_gb = np.linalg.inv(_grip_pose(arm)) @ _pose(Rbm, pb)
            Rt = _rot_between(Rbm[:, 0], np.array([0, 0, 1.0])) @ Rbm
            tip = env.bolt_points(name)["tip"]
            if np.linalg.norm(tip[:2] - seat.xy) <= 0.001:
                seat_tcp_xy = arm.fk(arm.target)[0][:2]
                break
            tip_z = max(float(tip[2]), seat.top_z + 0.10)
            for _ in range(2):
                pos = np.array([seat.xy[0], seat.xy[1], tip_z]) - Rt @ tip_local[:3]
                aligned = _pose(Rt, pos) @ np.linalg.inv(T_gb)
                required_z = arm.required_transfer_z(Rt, name, 0.10)
                if aligned[2, 3] >= required_z:
                    break
                tip_z += required_z - aligned[2, 3]
            if not arm.cart_transfer(aligned[:3, 3], aligned[:3, :3], speed=0.3, turn=0.5):
                return False
            seat_tcp_xy = aligned[:2, 3].copy()
    # The bolt can pivot in the fingers while the tool turns: re-measure it (planning only) before each stage.
    for tip_z, speed in ((seat.top_z + 0.06, 0.4), (seat.top_z + 0.01, 0.15), (seat.top_z + 0.01, 0.1),
                         (seat.top_z - 0.012, 0.05)):
        arm.hold(3)
        pb, Rbm = env.part_pose(name)
        if name not in env._contact_parts() or Rbm[2, 0] < math.cos(math.radians(15)):
            return False  # dropped or pivoted too far in the fingers
        T_gb = np.linalg.inv(_grip_pose(arm)) @ _pose(Rbm, pb)
        Rt = _rot_between(Rbm[:, 0], np.array([0, 0, 1.0])) @ Rbm
        pos = np.array([seat.xy[0], seat.xy[1], tip_z]) - Rt @ tip_local[:3]
        T = _pose(Rt, pos) @ np.linalg.inv(T_gb)
        if arm.v3:
            T[:2, 3] = seat_tcp_xy
        if not arm.cart_move(T[:3, 3], T[:3, :3], speed=speed, turn=0.5):
            return False
    arm.hold(10, gripper=1.0)
    arm.held_part = None
    g = _grip_pose(arm)
    if arm.v3:
        ok = arm.cart_move(g[:3, 3] + np.array([0, 0, 0.15]), g[:3, :3], speed=0.3)
        if ok:
            _LAST_BOLT_INSERTION_Q = best[2].copy()
        return ok
    back = g[:3, 3] - g[:3, 2] * 0.08 + np.array([0, 0, 0.03])
    ok = arm.cart_move(back, g[:3, :3], speed=0.2)
    return ok and arm.cart_move(back + np.array([0, 0, 0.15]), g[:3, :3], speed=0.3)


def run(env, arm: Arm) -> bool:
    global _LAST_BOLT_INSERTION_Q
    _LAST_BOLT_INSERTION_Q = None
    goals = {g.part: g.seat for g in env.task.goals}
    bolt = next(n for n in goals if env.task.part(n).part.shape == "bolt")
    nut = next(n for n in goals if env.task.part(n).part.shape == "nut")
    home = arm.target.copy()
    if arm.v3 and arm.order == "nut_first":
        if not place_nut(env, arm, nut, goals[nut]):
            return False
        arm.joint_move(home)
        if not place_bolt(env, arm, bolt, goals[bolt]):
            return False
    else:
        if not place_bolt(env, arm, bolt, goals[bolt]):
            return False
        arm.joint_move(home)
        if not place_nut(env, arm, nut, goals[nut]):
            return False
    if arm.v3:
        arm.joint_move(home)
        arm.hold(5)
    return True
