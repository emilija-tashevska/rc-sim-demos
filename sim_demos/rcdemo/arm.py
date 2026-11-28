"""Kinematics and legal motion for the UR12e in a live TabletopEnv.

Planning reads the simulator's true state (privileged). Motion only ever goes through env.step with
joint_delta actions inside the contract: |increment| <= 0.05 rad, gripper target in [0, 1].
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from rc_engine.schema import JointDelta

NJ = 6
STEP_LIMIT = 0.05
# Stay well under the engine's 1.5 m/s TCP/elbow speed scaling so the commanded target is exact.
TCP_SPEED = 0.6  # m/s for planned Cartesian moves
JOINT_SPEED_STEP = 0.035  # rad per step for joint-space moves
DT = 0.05
TOOL0_STEP_LIMIT = 0.45 * DT
PAD_OFFSET = 0.082  # gripperframe -> finger pad centre along the approach (+z), measured at open


def rot_topdown(yaw: float) -> np.ndarray:
    """Gripperframe rotation with approach (z) straight down and finger-open axis (y) at heading `yaw`."""
    y = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def rotvec(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def expmap(v: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    ang = float(np.linalg.norm(v))
    mujoco.mju_axisAngle2Quat(q, v / ang if ang > 1e-12 else np.array([1.0, 0, 0]), ang)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class Recorder:
    """Per-step records a caller can attach to (observations are rendered by the env each step)."""

    actions: list[np.ndarray] = field(default_factory=list)
    observations: list = field(default_factory=list)
    results: list = field(default_factory=list)


class Arm:
    def __init__(self, env, on_step=None) -> None:
        self.env = env
        self.m = env.model
        self.ik_data = mujoco.MjData(self.m)
        self.site = env.tip
        self.tool0_body = self.m.body("tool0").id
        self.gripper = 1.0
        self.on_step = on_step  # callback(action[7], StepResult) after every applied step
        self.last = None
        robot_root = self.m.body_rootid[self.m.body("base_link").id]
        self.robot_geoms = {g for g in range(self.m.ngeom) if self.m.body_rootid[self.m.geom_bodyid[g]] == robot_root}

    # ------------------------------------------------------------------ kinematics

    @property
    def target(self) -> np.ndarray:
        return self.env.target.copy()

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = self.ik_data
        d.qpos[:] = self.env.data.qpos
        d.qpos[:NJ] = q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        return d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy()

    def fk_tool0(self, q: np.ndarray) -> np.ndarray:
        d = self.ik_data
        d.qpos[:] = self.env.data.qpos
        d.qpos[:NJ] = q
        mujoco.mj_kinematics(self.m, d)
        return d.xpos[self.tool0_body].copy()

    def ik(self, pos: np.ndarray, rot: np.ndarray, q0: np.ndarray, iters: int = 200, tol: float = 1e-4) -> np.ndarray | None:
        """Damped least squares on the arm joints (position + orientation of gripperframe)."""
        d, m = self.ik_data, self.m
        q = np.array(q0, dtype=float)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        lo, hi = m.jnt_range[:NJ, 0], m.jnt_range[:NJ, 1]
        for _ in range(iters):
            p, r = self.fk(q)
            ep = pos - p
            er = np.zeros(3)
            mujoco.mju_mat2Quat(qa := np.zeros(4), rot.ravel())
            mujoco.mju_mat2Quat(qb := np.zeros(4), r.ravel())
            mujoco.mju_subQuat(er, qa, qb)
            er = r @ er  # body-frame difference -> world
            err = np.concatenate([ep, er])
            if np.linalg.norm(ep) < tol and np.linalg.norm(er) < 10 * tol:
                return q
            mujoco.mj_jacSite(m, d, jp, jr, self.site)
            J = np.vstack([jp[:, :NJ], jr[:, :NJ]])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
            n = np.linalg.norm(dq)
            if n > 0.3:
                dq *= 0.3 / n
            q = q + dq
            if m.jnt_limited[0]:
                q = np.clip(q, lo, hi)
        return None

    def collisions(self, q: np.ndarray, ignore_parts: bool = True) -> list[str]:
        """Arm geoms touching the world (table, fixture, pedestal) at q, by kinematics only."""
        d, m = self.ik_data, self.m
        d.qpos[:] = self.env.data.qpos
        d.qpos[:NJ] = q
        mujoco.mj_forward(m, d)
        hits = []
        for c in d.contact[: d.ncon]:
            a, b = int(c.geom1), int(c.geom2)
            ra, rb = a in self.robot_geoms, b in self.robot_geoms
            if ra == rb or c.dist > 0.0:
                continue
            other = b if ra else a
            if ignore_parts and m.body_rootid[m.geom_bodyid[other]] != 0 and m.geom_bodyid[other] != 0:
                if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.body_rootid[m.geom_bodyid[other]]) != "fixture":
                    continue
            mine = a if ra else b
            hits.append(f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, mine)}~"
                        f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, other) or other}")
        return hits

    # ------------------------------------------------------------------ motion (legal actions only)

    def step(self, delta: np.ndarray, gripper: float | None = None):
        if gripper is not None:
            self.gripper = float(np.clip(gripper, 0.0, 1.0))
        delta = np.clip(np.asarray(delta, dtype=float), -STEP_LIMIT, STEP_LIMIT)
        start = self.target
        start_pos = self.fk_tool0(start)
        if np.linalg.norm(self.fk_tool0(start + delta) - start_pos) > TOOL0_STEP_LIMIT:
            lo, hi = 0.0, 1.0
            for _ in range(20):
                scale = 0.5 * (lo + hi)
                if np.linalg.norm(self.fk_tool0(start + scale * delta) - start_pos) <= TOOL0_STEP_LIMIT:
                    lo = scale
                else:
                    hi = scale
            delta *= lo
        result = self.env.step(JointDelta(values=tuple(float(v) for v in delta), gripper=self.gripper))
        self.last = result
        if self.on_step is not None:
            self.on_step(np.concatenate([delta, [self.gripper]]), result)
        return result

    def done(self) -> bool:
        return self.last is not None and self.last.done

    def joint_move(self, q_goal: np.ndarray, per_step: float = JOINT_SPEED_STEP) -> None:
        q_goal = np.asarray(q_goal, dtype=float)
        while not self.done():
            diff = q_goal - self.target
            if np.max(np.abs(diff)) < 1e-6:
                return
            n = max(1, math.ceil(np.max(np.abs(diff)) / per_step))
            self.step(diff / n)

    def cart_move(self, pos: np.ndarray, rot: np.ndarray, speed: float = TCP_SPEED, turn: float = 1.0,
                  check: bool = False) -> bool:
        """Straight-line TCP move with the orientation slerped, IK at each 20 Hz waypoint (`turn` rad/s cap).
        With `check`, refuse a path whose arm touches the table or fixture. Returns False if infeasible."""
        p0, r0 = self.fk(self.target)
        dist = float(np.linalg.norm(pos - p0))
        rv = rotvec(r0.T @ rot)
        ang = float(np.linalg.norm(rv))
        n = max(1, math.ceil(dist / (speed * DT)), math.ceil(ang / (turn * DT)))
        q = self.target
        waypoints = []
        for i in range(1, n + 1):
            s = i / n
            qi = self.ik(p0 + (pos - p0) * s, r0 @ expmap(rv * s), q)
            if qi is None or (check and self.collisions(qi)):
                return False
            waypoints.append(qi)
            q = qi
        for qi in waypoints:
            if self.done():
                return False
            self.joint_move(qi, per_step=STEP_LIMIT * 0.9)
        return True

    def hold(self, steps: int, gripper: float | None = None) -> None:
        for _ in range(steps):
            if self.done():
                return
            self.step(np.zeros(NJ), gripper)
