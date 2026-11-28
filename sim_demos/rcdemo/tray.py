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


def run(env, arm: Arm, name: str | None = None) -> bool:
    """Plan and execute one bolt_to_tray episode. Returns True if every motion was feasible."""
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
            return False
        z_grasp = max(z_grasp, zmin + TABLE_PAD_CLEAR)
    else:
        zmin = lowest_tip_z(arm, grasp_xy, rot)
        if zmin is None:
            return False
        z_grasp = zmin + TABLE_PAD_CLEAR

    ok = arm.cart_move(np.array([*grasp_xy, CARRY_Z]), rot, speed=0.8)
    ok = ok and arm.cart_move(np.array([*grasp_xy, z_grasp]), rot, speed=0.3)
    if not ok:
        return False
    arm.hold(12, gripper=0.0)
    lift_z = CARRY_Z + (0.08 if standing else 0.0)
    if not arm.cart_move(np.array([*grasp_xy, lift_z]), rot, speed=0.3):
        return False

    if not standing:
        place_yaw = _yaw_choice(tray_yaw + math.pi / 2, yaw) if part.shape == "bolt" else yaw
        prot = rot_topdown(place_yaw)
        ok = arm.cart_move(np.array([*c[:2], CARRY_Z]), prot, speed=0.8)
        ok = ok and arm.cart_move(np.array([*c[:2], z_grasp + 0.03]), prot, speed=0.25)
        arm.hold(10, gripper=1.0)
        ok = ok and arm.cart_move(np.array([*c[:2], CARRY_Z]), prot, speed=0.5)
        return ok

    # Standing bolt: set it upright at one end of the tray, let go, then tip it over along the tray.
    hang = float(arm.fk(arm.target)[0][2]) - float(env.part_pose(name)[0][2])  # tip above the part centre
    start = c - tdir * 0.045
    floor_z = tray.floor_z
    centre_z_release = floor_z + 0.012 + 0.5 * length
    ok = arm.cart_move(np.array([*start[:2], lift_z]), rot, speed=0.8)
    ok = ok and arm.cart_move(np.array([*start[:2], centre_z_release + hang]), rot, speed=0.25)
    arm.hold(10, gripper=1.0)
    top_z = floor_z + length
    ok = ok and arm.cart_move(np.array([*start[:2], top_z + 0.10]), rot, speed=0.4)
    arm.hold(8, gripper=0.0)
    push_yaw = _yaw_choice(tray_yaw + math.pi / 2, yaw)
    push_rot = rot_topdown(push_yaw)
    behind = start - tdir * 0.05
    push_z = top_z - 0.03 + PAD_OFFSET
    ok = ok and arm.cart_move(np.array([*behind[:2], top_z + 0.10]), push_rot, speed=0.5)
    ok = ok and arm.cart_move(np.array([*behind[:2], push_z]), push_rot, speed=0.25)
    ok = ok and arm.cart_move(np.array([*(start + tdir * 0.07)[:2], push_z]), push_rot, speed=0.15)
    ok = ok and arm.cart_move(np.array([*(start + tdir * 0.07)[:2], CARRY_Z]), push_rot, speed=0.4)
    return ok
