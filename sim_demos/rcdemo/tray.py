"""bolt_to_tray: pick the one part on the table and leave it lying in the tray."""
from __future__ import annotations

import math

import numpy as np

from .arm import PAD_OFFSET, Arm, rot_topdown, wrap

CARRY_Z = 0.25  # gripperframe height for transfers
TABLE_PAD_CLEAR = 0.004  # open pads this far above the lowest collision-free height when grasping
STANDING_AZ = 0.5  # |bolt axis . z| above this: bolt stands/leans, otherwise it lies


def _yaw_choice(yaw: float, ref: float) -> float:
    return min((yaw, yaw + math.pi), key=lambda v: abs(wrap(v - ref)))


def lowest_tip_z(arm: Arm, xy: np.ndarray, rot: np.ndarray, top: float = 0.30) -> float | None:
    """Lowest gripperframe height above xy with open fingers clear of the table and fixture."""
    best, q = None, arm.target
    for z in np.arange(top, 0.0, -0.002):
        qi = arm.ik(np.array([xy[0], xy[1], z]), rot, q, iters=400)
        if qi is None or arm.collisions(qi):
            break
        best, q = float(z), qi
    return best


def bolt_ends(env, name: str) -> tuple[np.ndarray, np.ndarray, float]:
    """(lower end, upper end, length) of a bolt along its axis, from its collider extents."""
    p, R = env.part_pose(name)
    a = R[:, 0]
    cols = env.task.parts[[tp.name for tp in env.task.parts].index(name)].part.colliders
    lo = min(c.pos[0] - c.half for c in cols)
    hi = max(c.pos[0] + c.half for c in cols)
    e1, e2 = p + a * lo, p + a * hi
    return (e1, e2, hi - lo) if e1[2] < e2[2] else (e2, e1, hi - lo)


def grasp_parameters(env, arm: Arm, name: str | None = None) -> dict | None:
    tp = env.task.parts[0] if name is None else next(t for t in env.task.parts if t.name == name)
    name, part = tp.name, tp.part
    p, R = env.part_pose(name)
    _, r0 = arm.fk(arm.target)
    head0 = math.atan2(r0[1, 1], r0[0, 1])
    tray = env.seats["tray"]
    c = tray.world((0.0, 0.0))
    tdir = tray.world((0.0, 1.0)) - c
    tdir = tdir / np.linalg.norm(tdir)
    tray_yaw = math.atan2(tdir[1], tdir[0])
    standing = part.shape == "bolt" and abs(R[2, 0]) > STANDING_AZ

    if part.shape == "bolt" and not standing:
        axis = R[:, 0]
        yaw = _yaw_choice(math.atan2(axis[1], axis[0]) + math.pi / 2, head0)
        grasp_xy = p[:2]
    elif standing:
        yaw = head0
        low, up, length = bolt_ends(env, name)
        grasp_xy = (up - 0.02 * (up - low) / np.linalg.norm(up - low))[:2]
    else:
        yaw = head0
        grasp_xy = p[:2]
    rot = rot_topdown(yaw)

    if standing:
        grasp_pad_z = float(up[2]) - 0.022
        z_grasp = grasp_pad_z + PAD_OFFSET
        zmin = lowest_tip_z(arm, grasp_xy, rot)
        if zmin is None:
            return None
        z_grasp = max(z_grasp, zmin + TABLE_PAD_CLEAR)
    else:
        zmin = lowest_tip_z(arm, grasp_xy, rot)
        if zmin is None:
            return None
        z_grasp = zmin + TABLE_PAD_CLEAR
    return {"name": name, "part": part, "p": p, "R": R, "standing": standing, "yaw": yaw, "rot": rot,
            "grasp_xy": grasp_xy, "z_grasp": z_grasp, "tray": tray, "c": c,
            "tray_yaw": tray_yaw, "tdir": tdir,
            "up": up if standing else None,
            "low": low if standing else None, "length": length if standing else None}


def grasp_reachable(env, arm: Arm, name: str) -> bool:
    grasp = grasp_parameters(env, arm, name)
    if grasp is None:
        return False
    q = arm.ik(np.array([*grasp["grasp_xy"], grasp["z_grasp"]]), grasp["rot"], arm.target, iters=400)
    return (q is not None and not arm.collisions(q)
            and arm.gripper_reaches_part_surface(name))


def _placement_candidates(env, tray, centre: np.ndarray, part, standing: bool) -> list[np.ndarray]:
    centre_local = tray.local(centre[:2])
    fixture_local = tray.local(np.array([env.fixture_pose.x, env.fixture_pose.y]))
    away = centre_local - fixture_local
    primary = int(np.argmax(np.abs(away)))
    width = 0.5 * max(float(getattr(part, key, 0.0))
                      for key in ("diameter", "across_flats", "outer_diameter", "head_diameter"))
    half_extent = np.array([width, width])
    if part.shape == "bolt" and not standing:
        half_extent[1] = 0.5 * float(part.length)
    bounds = np.maximum(0.0, np.asarray(tray.half) - half_extent - 0.005)
    secondary = 1 - primary
    primary_values = np.linspace(-bounds[primary], bounds[primary], 7) if bounds[primary] else [0.0]
    secondary_bound = min(0.02, bounds[secondary])
    secondary_values = (-secondary_bound, 0.0, secondary_bound) if secondary_bound else (0.0,)
    candidates = []
    for a in primary_values:
        for b in secondary_values:
            local = centre_local.copy()
            local[primary] += a
            local[secondary] += b
            candidates.append(np.asarray(tray.world(local)[:2]))
    return sorted(candidates, key=env.fixture_pose.distance, reverse=True)


def _safe_release_height(arm: Arm, xy: np.ndarray, approach_z: float, release_z: float,
                         rot: np.ndarray, retreat_z: float | None = None,
                         retreat_speed: float = 0.2) -> float | None:
    steps = max(0, math.ceil((approach_z - release_z) / 0.01))
    for i in range(steps + 1):
        z = min(approach_z, release_z + i * 0.01)
        q_start = arm.target
        descent = arm.cart_waypoints(np.array([xy[0], xy[1], z]), rot, speed=0.25,
                                     check=True, q_start=q_start, clearance=0.04)
        if descent is None:
            continue
        if retreat_z is not None:
            q_release = descent[-1] if descent else q_start
            current_gripper = arm.env.data.qpos[arm.gripper_qpos_adr].copy()
            arm.env.data.qpos[arm.gripper_qpos_adr] = arm.predict_gripper_qpos(1.0, 10)
            try:
                ascent = arm.cart_waypoints(
                    np.array([xy[0], xy[1], retreat_z]), rot, speed=retreat_speed,
                    check=True, q_start=q_release, clearance=0.04
                )
            finally:
                arm.env.data.qpos[arm.gripper_qpos_adr] = current_gripper
            if ascent is None:
                continue
        return float(z)
    return None


def _placement_xy(env, arm: Arm, tray, centre: np.ndarray, part, standing: bool,
                  rot: np.ndarray, approach_z: float, release_z: float) -> tuple[np.ndarray, float] | None:
    if not arm.v3:
        return centre[:2].copy(), release_z
    for xy in _placement_candidates(env, tray, centre, part, standing):
        safe_z = _safe_release_height(arm, xy, approach_z, release_z, rot)
        if safe_z is not None:
            return xy, safe_z
    return None


def run(env, arm: Arm, name: str | None = None) -> bool:
    """Plan and execute one bolt_to_tray episode. Returns True if every motion was feasible."""
    home = arm.target.copy()
    grasp = grasp_parameters(env, arm, name)
    if grasp is None:
        return False
    name, part = grasp["name"], grasp["part"]
    p, R = grasp["p"], grasp["R"]
    standing, yaw, rot = grasp["standing"], grasp["yaw"], grasp["rot"]
    grasp_xy, z_grasp = grasp["grasp_xy"], grasp["z_grasp"]
    tray, c, tray_yaw, tdir = grasp["tray"], grasp["c"], grasp["tray_yaw"], grasp["tdir"]
    up, low, length = grasp["up"], grasp["low"], grasp["length"]

    ok = arm.cart_move(np.array([*grasp_xy, CARRY_Z]), rot, speed=0.8)
    ok = ok and arm.recovery_miss(grasp_xy, z_grasp, rot)
    ok = ok and arm.cart_move(np.array([*grasp_xy, z_grasp]), rot, speed=0.3)
    if not ok:
        return False
    arm.hold(12, gripper=0.0)
    arm.held_part = name
    lift_z = CARRY_Z + (0.08 if standing else 0.0)
    if not arm.cart_move(np.array([*grasp_xy, lift_z]), rot, speed=0.3):
        return False

    if not standing:
        place_yaw = _yaw_choice(tray_yaw + math.pi / 2, yaw) if part.shape == "bolt" else yaw
        prot = rot_topdown(place_yaw)
        release_z = z_grasp + 0.03
        approach_z = max(CARRY_Z, arm.required_transfer_z(prot, name)) if arm.v3 else CARRY_Z
        retreat_z = max(approach_z, arm.fixture_top_z + 0.35) if arm.v3 else CARRY_Z
        if arm.v3:
            place_xy = None
            for candidate in _placement_candidates(env, tray, c, part, False):
                target = np.array([*candidate, approach_z])
                if not arm.cart_transfer(target, prot, speed=0.8):
                    continue
                candidate_release = _safe_release_height(
                    arm, candidate, approach_z, release_z, prot, retreat_z
                )
                if candidate_release is not None:
                    place_xy, release_z = candidate, candidate_release
                    break
            if place_xy is None:
                return False
            ok = True
        else:
            placement = _placement_xy(env, arm, tray, c, part, False, prot, approach_z, release_z)
            if placement is None:
                return False
            place_xy, release_z = placement
            target = np.array([*place_xy, approach_z])
            ok = arm.cart_move(target, prot, speed=0.8)
        ok = ok and arm.cart_move(np.array([*place_xy, release_z]), prot, speed=0.25, check=arm.v3)
        arm.hold(10, gripper=1.0)
        arm.held_part = None
        ok = ok and arm.cart_move(np.array([*place_xy, retreat_z]), prot, speed=0.2, check=arm.v3)
        if ok and arm.v3:
            arm.joint_move(home)
            arm.hold(5)
        return ok

    # Standing bolt: set it upright at one end of the tray, let go, then tip it over along the tray.
    hang = float(arm.fk(arm.target)[0][2]) - float(env.part_pose(name)[0][2])  # tip above the part centre
    floor_z = tray.floor_z
    centre_z_release = floor_z + 0.012 + 0.5 * length
    release_z = centre_z_release + hang
    approach_z = max(lift_z, arm.required_transfer_z(rot, name)) if arm.v3 else lift_z
    top_z = floor_z + length
    if arm.v3:
        place_xy = None
        for candidate in _placement_candidates(env, tray, c, part, True):
            start_candidate = candidate - tdir[:2] * 0.045
            target = np.array([*start_candidate, approach_z])
            if not arm.cart_transfer(target, rot, speed=0.8):
                continue
            safe_z = _safe_release_height(
                arm, start_candidate, approach_z, release_z, rot, top_z + 0.10, retreat_speed=0.2
            )
            if safe_z is not None:
                place_xy, safe_release_z = candidate, safe_z
                start = start_candidate
                break
        if place_xy is None:
            return False
        ok = True
    else:
        place_xy, safe_release_z = c[:2].copy(), release_z
        start = place_xy - tdir[:2] * 0.045
        target = np.array([*start, approach_z])
        ok = arm.cart_move(target, rot, speed=0.8)
    ok = ok and arm.cart_move(np.array([*start, safe_release_z]), rot, speed=0.25, check=arm.v3)
    arm.hold(10, gripper=1.0)
    arm.held_part = None
    ok = ok and arm.cart_move(np.array([*start[:2], top_z + 0.10]), rot, speed=0.2, check=arm.v3)
    arm.hold(8, gripper=0.0)
    push_yaw = _yaw_choice(tray_yaw + math.pi / 2, yaw)
    push_rot = rot_topdown(push_yaw)
    behind = start - tdir * 0.05
    push_z = top_z - 0.03 + PAD_OFFSET
    ok = ok and arm.cart_move(np.array([*behind, top_z + 0.10]), push_rot, speed=0.5, check=arm.v3)
    ok = ok and arm.cart_move(np.array([*behind, push_z]), push_rot, speed=0.25, check=arm.v3)
    push_end = start + tdir[:2] * 0.07
    ok = ok and arm.cart_move(np.array([*push_end, push_z]), push_rot, speed=0.15, check=arm.v3)
    retreat_z = max(approach_z, arm.fixture_top_z + 0.35) if arm.v3 else CARRY_Z
    ok = ok and arm.cart_move(np.array([*push_end, retreat_z]), push_rot, speed=0.4, check=arm.v3)
    if ok and arm.v3:
        arm.joint_move(home)
        arm.hold(5)
    return ok
