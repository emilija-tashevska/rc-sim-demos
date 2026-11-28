"""Physics-only checks: no GL context and no policy decisions mocked."""
import base64
import importlib.util
import json
import os
from pathlib import Path
import sys
import zlib

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get("RC_REPRO_ENGINE", str(ROOT / "twin")))
spec = importlib.util.spec_from_file_location("fixture_repros", ROOT / "training/scripts/fixture_repros.py")
repro = importlib.util.module_from_spec(spec)
spec.loader.exec_module(repro)


@pytest.fixture(params=[2, 3, 4])
def scene(request, monkeypatch):
    monkeypatch.setenv("RC_SAFETY_STOP", "enforce")
    recipe = json.loads((ROOT / f"eval/fixture_repros/rep{request.param}.json").read_text())
    return recipe, repro.make_env(recipe, "workshop")


def test_fixed_layout_and_repeated_reset(scene):
    recipe, env = scene
    assert env.enforce_safety_stop
    assert not env.render
    assert env.active_clutter == ()
    assert env.fixture_pose.x == recipe["fixture"]["xy"][0]
    assert np.isclose(np.degrees(env.fixture_pose.yaw), recipe["fixture"]["yaw_deg"])
    initial = env.data.qpos.copy()
    env.reset(recipe["visual_seed"], options={"profile": "public", "room": "workshop"})
    np.testing.assert_array_equal(env.data.qpos, initial)
    assert {g.part: g.seat for g in env.task.goals} == {"small_bolt": "bore_m16", "nut": "hex_m30"}
    assert env.task.decoys[0].part == "large_bolt"


def test_requested_pose_survives_settle(scene):
    recipe, env = scene
    nut_tilt = np.degrees(env._tilt("nut"))
    assert nut_tilt > 85 if recipe["parts"]["nut"]["pose"] == "on_edge" else nut_tilt < 5
    if recipe["rep"] == 3:
        assert 120 < np.degrees(env._tilt("small_bolt")) < 175
        assert np.linalg.norm(env.part_pose("small_bolt")[0][:2] - recipe["parts"]["small_bolt"]["xy"]) < .015


def test_state_roundtrip_and_measurement_units(scene):
    import mujoco
    _recipe, env = scene
    record = repro.state_record(env)
    state = np.frombuffer(zlib.decompress(base64.b64decode(record["state_z"])), dtype="<f8")
    assert len(state) == record["state_n"]
    restored = mujoco.MjData(env.model)
    mujoco.mj_setState(env.model, restored, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(env.model, restored)
    for name, body in env.part_body.items():
        np.testing.assert_allclose(restored.xpos[body], env.data.xpos[body], atol=1e-12)
    for goal in record["truth"]["goals"]:
        for measure in goal["measures"]:
            assert measure["unit"] == ("deg" if measure["label"].endswith(("tilt", "flat alignment")) else "mm")


def test_signature_is_not_automatically_a_failure():
    event = dict(type="log", step=321, text="[scripted] close-up says nut_m24")
    result = dict(rep=4, success=True, steps=877)
    diagnosis = repro.diagnose(result, [event], {"goals": []})
    assert diagnosis["terminal"] == "success"
    assert diagnosis["first_signature"]["step"] == 321


def test_safety_stop_takes_priority_over_timeout():
    result = dict(rep=3, success=False, steps=101, protective_stop={"limit": "tcp_speed"})
    diagnosis = repro.diagnose(result, [], {"goals": []})
    assert diagnosis["terminal"] == "protective stop"
    assert not diagnosis["historical_signature_observed"]
