"""Two-pass episode capture: plan blind (no rendering) to find a successful legal action sequence, then replay it
with rendering and record only what the policy sees, exactly as the judged engine sends it (JPEG q90, 4:4:4)."""
from __future__ import annotations

import io
import math
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from rc_engine.arm_limits import SafetyBox, box_margin, joint_violation
from rc_engine.embodiment import HOME_Q
from rc_engine.schema import JointDelta

from .arm import Arm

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


def plan(env, seed: int, planner) -> tuple[list[np.ndarray], object]:
    """Blind pass: returns the legal [6 deltas + gripper] actions and the final StepResult."""
    env.render = False
    env.reset(seed)
    actions: list[np.ndarray] = []
    arm = Arm(env, on_step=lambda a, r: actions.append(a))
    planner(env, arm)
    while not arm.done() and env.step_count < env.spec.episode_length:
        arm.hold(1)
    return actions, arm.last


def record(env, seed: int, actions: list[np.ndarray]) -> tuple[Episode, object]:
    """Rendered replay of a planned action sequence; records policy-visible observations only."""
    env.render = True
    obs = env.reset(seed)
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
    check_box = env._check_box

    def capture_safety(data) -> None:
        sample_safety(data)
        check_box(data)

    env._check_box = capture_safety
    try:
        for a in actions:
            result = env.step(JointDelta(values=tuple(float(v) for v in a[:6]), gripper=float(a[6])))
            ep.state.append(np.array([*obs.joint_pos, obs.gripper], dtype=np.float32))
            ep.velocity.append(np.asarray(obs.joint_vel, dtype=np.float32))
            ep.action.append(np.array([*result.obs.joint_pos, a[6]], dtype=np.float32))
            ep.deltas.append(np.asarray(a, dtype=np.float32))
            for cam in CAMERAS:
                ep.images[cam].append(jpeg_roundtrip_bytes(obs.images[cam]))
            obs = result.obs
            if result.done:
                break
    finally:
        env._check_box = check_box
    ep.meta.update(metrics)
    ep.meta["protective_stop"] = env.protective_stop
    return ep, result
