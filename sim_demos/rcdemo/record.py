"""Two-pass episode capture: plan blind (no rendering) to find a successful legal action sequence, then replay it
with rendering and record only what the policy sees, exactly as the judged engine sends it (JPEG q90, 4:4:4)."""
from __future__ import annotations

import io
import math
from dataclasses import dataclass, field

import mujoco
import numpy as np
from PIL import Image

from rc_engine.arm_limits import SafetyBox, box_margin, joint_violation
from rc_engine.embodiment import HOME_Q
from rc_engine.schema import JointDelta

from .arm import Arm, geom_bottom_z
from .v3 import prepare_episode

CAMERAS = ("left", "right", "wrist")
JPEG_QUALITY = 90  # the engine's --jpeg-quality default; scoring and practice use it


def jpeg_roundtrip_bytes(frame: np.ndarray) -> bytes:
    """Same encoder settings as rc_engine.schema._jpeg_b64 (the bytes the policy decodes)."""
    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="JPEG", quality=JPEG_QUALITY, subsampling=0, optimize=False,
                                progressive=False)
    return buf.getvalue()


def decode_jpeg(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


@dataclass
class Episode:
    task_id: str
    seed: int
    instruction: str
    meta: dict
    state: list[np.ndarray] = field(default_factory=list)  # float32[7]: joint_pos + gripper opening
    velocity: list[np.ndarray] = field(default_factory=list)  # float32[6]
    action: list[np.ndarray] = field(default_factory=list)  # float32[7]: next joint_pos + gripper command
    images: dict[str, list[bytes]] = field(default_factory=lambda: {c: [] for c in CAMERAS})
    deltas: list[np.ndarray] = field(default_factory=list)  # the legal joint_delta actions actually sent


class PlannedActions(list):
    def __init__(self) -> None:
        super().__init__()
        self.transfer_steps: list[bool] = []
        self.transfer_parts: list[str | None] = []
        self.planner_success = True


def plan(env, seed: int, planner, v3: bool = False) -> tuple[list[np.ndarray], object]:
    """Blind pass: returns the legal [6 deltas + gripper] actions and the final StepResult."""
    env.render = False
    env.reset(seed)
    actions = PlannedActions()
    arm = None

    def capture_action(action, _result) -> None:
        actions.append(action)
        actions.transfer_steps.append(bool(arm._transfer_active))
        actions.transfer_parts.append(arm.held_part if arm._transfer_active else None)

    arm = Arm(env, on_step=capture_action, v3=v3)
    meta, _ = prepare_episode(env, seed, arm, v3)
    env._v3_meta = meta
    planner_success = planner(env, arm)
    if v3:
        actions.planner_success = bool(planner_success)
    if not v3:
        while not arm.done() and env.step_count < env.spec.episode_length:
            arm.hold(1)
    return actions, arm.last


def record(env, seed, actions: list[np.ndarray], v3: bool = False) -> tuple[Episode, object]:
    """Rendered replay of a planned action sequence; records policy-visible observations only."""
    env.render = True
    obs = env.reset(seed)
    arm = Arm(env, v3=v3)
    meta, fresh_obs = prepare_episode(env, seed, arm, v3)
    if fresh_obs is not None:
        obs = fresh_obs
    ep = Episode(task_id=env.spec.task_id, seed=seed, instruction=env.spec.sentence(), meta={})
    result = None
    safety = SafetyBox(env.model)
    metrics = {
        "max_tool0_speed_mps": 0.0,
        "min_safety_box_margin_m": math.inf,
        "j1_home_delta_deg_min": math.inf,
        "j1_home_delta_deg_max": -math.inf,
        "j3_deg_min": math.inf,
        "j3_deg_max": -math.inf,
        "joint_violation": None,
    }

    def sample_safety(data) -> None:
        q = data.qpos[safety.qadr]
        j1_home_delta_deg = float(np.degrees(q[0] - HOME_Q[0]))
        j3_deg = float(np.degrees(q[2]))
        metrics["max_tool0_speed_mps"] = max(metrics["max_tool0_speed_mps"], safety.speed(data))
        metrics["min_safety_box_margin_m"] = min(metrics["min_safety_box_margin_m"],
                                                  box_margin(safety.points(data)))
        metrics["j1_home_delta_deg_min"] = min(metrics["j1_home_delta_deg_min"], j1_home_delta_deg)
        metrics["j1_home_delta_deg_max"] = max(metrics["j1_home_delta_deg_max"], j1_home_delta_deg)
        metrics["j3_deg_min"] = min(metrics["j3_deg_min"], j3_deg)
        metrics["j3_deg_max"] = max(metrics["j3_deg_max"], j3_deg)
        violation = joint_violation(q)
        if violation is not None and metrics["joint_violation"] is None:
            metrics["joint_violation"] = [violation[0], float(violation[1])]

    sample_safety(env.data)
    max_fixture_force = 0.0
    fixture_geoms = arm.fixture_geoms
    check_box = env._check_box

    def capture_safety(data) -> None:
        nonlocal max_fixture_force
        sample_safety(data)
        for contact_id in range(data.ncon):
            contact = data.contact[contact_id]
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            if ((geom1 in arm.robot_geoms and geom2 in fixture_geoms)
                    or (geom2 in arm.robot_geoms and geom1 in fixture_geoms)):
                force = np.zeros(6)
                mujoco.mj_contactForce(env.model, data, contact_id, force)
                max_fixture_force = max(max_fixture_force, float(abs(force[0])))
        check_box(data)

    env._check_box = capture_safety
    min_transfer_clearance = math.inf
    transfer_steps = getattr(actions, "transfer_steps", [])
    transfer_parts = getattr(actions, "transfer_parts", [])
    previous_tip = env.data.site_xpos[env.tip].copy()
    try:
        for i, a in enumerate(actions):
            transfer = i < len(transfer_steps) and transfer_steps[i]
            transfer_part = transfer_parts[i] if i < len(transfer_parts) else None
            arm.held_part = transfer_part if transfer else None
            result = env.step(JointDelta(values=tuple(float(v) for v in a[:6]), gripper=float(a[6])))
            current_tip = env.data.site_xpos[env.tip].copy()
            if (transfer and transfer_part is not None
                    and np.linalg.norm(current_tip[:2] - previous_tip[:2]) > 1e-5
                    and arm._segment_over_fixture(previous_tip[:2], current_tip[:2])):
                heights = [geom_bottom_z(env.model, env.data, geom) for geom in arm.gripper_geoms]
                body = env.part_body[transfer_part]
                heights.extend(geom_bottom_z(env.model, env.data, geom) for geom in range(env.model.ngeom)
                               if int(env.model.geom_bodyid[geom]) == body
                               and (env.model.geom_contype[geom] or env.model.geom_conaffinity[geom]))
                if heights:
                    min_transfer_clearance = min(min_transfer_clearance,
                                                 min(heights) - arm.fixture_top_z)
            ep.state.append(np.array([*obs.joint_pos, obs.gripper], dtype=np.float32))
            ep.velocity.append(np.asarray(obs.joint_vel, dtype=np.float32))
            ep.action.append(np.array([*result.obs.joint_pos, a[6]], dtype=np.float32))
            ep.deltas.append(np.asarray(a, dtype=np.float32))
            for cam in CAMERAS:
                ep.images[cam].append(jpeg_roundtrip_bytes(obs.images[cam]))
            obs = result.obs
            previous_tip = current_tip
            if env.protective_stop is not None or (result.done and not v3):
                break
    finally:
        env._check_box = check_box
    ep.meta = {**meta, **metrics, "protective_stop": env.protective_stop}
    if v3:
        ep.meta["max_fixture_force_N"] = max_fixture_force
        ep.meta["min_transfer_clearance_m"] = (
            None if math.isinf(min_transfer_clearance) else min_transfer_clearance
        )
    return ep, result
