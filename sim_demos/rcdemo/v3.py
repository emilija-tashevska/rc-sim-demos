from __future__ import annotations

import math
import random
from dataclasses import replace

import mujoco
import numpy as np
from rc_engine.arm_limits import SafetyBox, box_margin, joint_violation


def _draw_variant(task_id: str, seed: int, enabled: bool, recovery_allowed: bool = True) -> tuple[random.Random, dict]:
    if not enabled:
        return random.Random(0), {}
    rng = random.Random(f"v3:{task_id}:{seed}")
    placement = "random" if rng.random() < 0.5 else "engine"
    recovery_draw = rng.random()
    recovery_rate = 0.15 / 0.35 if task_id == "bolt_to_tray" else 0.15
    recovery = recovery_allowed and recovery_draw < recovery_rate
    order = None
    if task_id == "bolt_and_nut_to_fixture":
        order = "bolt_first" if rng.random() < 0.5 else "nut_first"
    return rng, {"placement": placement, "recovery": recovery, "order": order}


def _start_states(env) -> tuple[str | None, str | None]:
    bolt_start = nut_start = None
    goals = {goal.part for goal in env.task.goals}
    for name in goals:
        part = env.task.part(name).part
        _pos, rotation = env.part_pose(name)
        if part.shape == "bolt":
            z = abs(float(rotation[2, 0]))
            bolt_start = "lying" if z <= 0.5 else "standing" if z >= math.cos(math.radians(10)) else "leaning"
        elif part.shape == "nut":
            nut_start = "flat" if abs(float(rotation[2, 2])) >= math.cos(math.radians(20)) else "edge"
    return bolt_start, nut_start


def _part_radius(part) -> float:
    return 0.5 * max(float(getattr(part, key, 0.0)) for key in
                     ("length", "diameter", "across_flats", "outer_diameter", "head_diameter"))


def _inside_fixture(env, xy: np.ndarray, radius: float) -> bool:
    margin = 0.02 + radius
    if env.fixture_pose.distance(xy) <= margin:
        return True
    for seat in env.seats.values():
        if seat.kind == "tray":
            local = seat.local(xy)
            if abs(local[0]) <= seat.half[0] + margin and abs(local[1]) <= seat.half[1] + margin:
                return True
        else:
            seat_radius = max(seat.radius, seat.apothem)
            if np.linalg.norm(np.asarray(seat.xy) - xy) <= margin + seat_radius:
                return True
    return False


def _grasp_reachable(env, arm, name: str) -> bool:
    if env.spec.task_id == "bolt_to_tray":
        from .tray import grasp_reachable
        reachable = grasp_reachable(env, arm, name)
    else:
        from .fixture import grasp_reachable
        reachable = grasp_reachable(env, arm, name)
    if not reachable:
        return False
    safety = SafetyBox(env.model)
    q = arm.ik_data.qpos[safety.qadr]
    return box_margin(safety.points(arm.ik_data)) >= 0.0 and joint_violation(q) is None


def _place_goal_parts(env, arm, rng: random.Random, layout: dict) -> None:
    names = [goal.part for goal in env.task.goals]
    all_parts = [tp.name for tp in env.task.parts] + list(env.active_clutter)
    goal_names = set(names)
    fixed_qpos = {
        other: env.data.qpos[env.part_qpos[other]:env.part_qpos[other] + 7].copy()
        for other in all_parts if other not in goal_names
    }
    for name in names:
        part = env.task.part(name).part
        radius = _part_radius(part)
        pos, rotation = env.part_pose(name)
        original_pos = pos.copy()
        original_quat = env.data.qpos[env.part_qpos[name] + 3:env.part_qpos[name] + 7].copy()
        start_yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        z_rotation = np.eye(3)
        placed = None
        for _ in range(2000):
            xy = np.array([rng.uniform(0.50, 0.88), rng.uniform(-0.50, 0.28)])
            if _inside_fixture(env, xy, radius):
                continue
            if any(
                other != name and np.linalg.norm(env.part_pose(other)[0][:2] - xy) < 0.06
                for other in all_parts
            ):
                continue
            yaw = rng.uniform(-math.pi, math.pi)
            c, s = math.cos(yaw), math.sin(yaw)
            z_rotation[:2, :2] = ((c, -s), (s, c))
            new_rotation = z_rotation @ rotation
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, np.ascontiguousarray(new_rotation).ravel())
            new_pos = pos.copy()
            new_pos[:2] = xy
            env._set_part(env.data, name, new_pos, quat)
            mujoco.mj_forward(env.model, env.data)
            if not _grasp_reachable(env, arm, name):
                env._set_part(env.data, name, original_pos, original_quat)
                mujoco.mj_forward(env.model, env.data)
                continue
            placed = (new_pos, quat, start_yaw + yaw)
            break
        if placed is None:
            raise RuntimeError(f"no reachable random placement found for {name}")
        new_pos, quat, yaw = placed
        layout[name] = replace(layout[name], xy=new_pos[:2].copy(), yaw=yaw,
                               pos=new_pos.copy(), quat=quat.copy())

    stable_steps = 0
    goal_dofs = [env.part_dof[name] for name in names]
    goal_radii = [_part_radius(env.task.part(name).part) for name in names]
    for _ in range(12000):
        mujoco.mj_step(env.model, env.data)
        speed = max(
            float(np.linalg.norm(env.data.qvel[dof:dof + 3]))
            + float(np.linalg.norm(env.data.qvel[dof + 3:dof + 6])) * radius
            for dof, radius in zip(goal_dofs, goal_radii)
        )
        stable_steps = stable_steps + 1 if speed < 1e-3 else 0
        if stable_steps >= 5:
            break
    if stable_steps < 5:
        raise RuntimeError("randomly placed goal parts did not settle below 1e-3 m/s")
    for other, qpos in fixed_qpos.items():
        env.data.qpos[env.part_qpos[other]:env.part_qpos[other] + 7] = qpos
    env.data.qvel[:] = 0.0
    env.data.time = 0.0
    mujoco.mj_forward(env.model, env.data)
    env._refresh_scene_kinematics()

    for name in names:
        pos, rotation = env.part_pose(name)
        quat = env.data.qpos[env.part_qpos[name] + 3:env.part_qpos[name] + 7].copy()
        layout[name] = replace(layout[name], xy=pos[:2].copy(), pos=pos.copy(), quat=quat)


def prepare_episode(env, seed: int, arm, enabled: bool) -> tuple[dict, object | None]:
    recovery_allowed = not (
        env.spec.task_id == "bolt_to_tray"
        and not any(env.task.part(goal.part).part.shape == "bolt" for goal in env.task.goals)
    )
    rng, variant = _draw_variant(env.spec.task_id, seed, enabled, recovery_allowed)
    arm.v3 = enabled
    arm.allow_after_done = enabled
    arm.recovery_pending = bool(variant.get("recovery", False))
    arm.order = variant.get("order")
    env._v3_meta = {**variant, "bolt_start": None, "nut_start": None,
                    "max_fixture_force_N": None, "min_transfer_clearance_m": None}
    if not enabled:
        return {}, None
    fresh_obs = None
    if enabled and variant["placement"] == "random":
        _ep, layout = env._draw_episode(seed, env.episode.profile, env.episode.room_option)
        _place_goal_parts(env, arm, rng, layout)
        env._start_xy = {tp.name: env.part_pose(tp.name)[0][:2] for tp in env.task.parts}
        slots = env._tray_slots()
        env._start_dist = [env._goal_distance(goal, *slots.get(goal.part, (0, 1))) for goal in env.task.goals]
        env._first_met = [-1] * len(env.task.goals)
        env.last_eval = None
        env.hold = 0
        env.hold_quality, env.hold_quality_limit = 1.0, None
        env._goal_episode = None
        env._capture_episode_goal(env.episode, layout)
        fresh_obs = env._obs()
    bolt_start, nut_start = _start_states(env)
    meta = {**variant, "bolt_start": bolt_start, "nut_start": nut_start,
            "max_fixture_force_N": None, "min_transfer_clearance_m": None}
    env._v3_meta = meta
    return meta, fresh_obs
