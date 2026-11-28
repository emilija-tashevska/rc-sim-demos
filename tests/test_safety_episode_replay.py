import importlib.util
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("safety_record", ROOT / "training/scripts/replay_safety_episode.py")
record = importlib.util.module_from_spec(spec)
spec.loader.exec_module(record)


def squeezed_box():
    model = mujoco.MjModel.from_xml_string('''<mujoco><option gravity="0 0 0"/>
      <worldbody>
        <geom name="wall_left" type="box" size=".05 .1 .1" pos="-.099 0 0"/>
        <geom name="wall_right" type="box" size=".05 .1 .1" pos=".099 0 0"/>
        <body name="gripper/test"><freejoint/>
          <geom name="pad" type="box" size=".05 .05 .05" mass="1"/>
        </body>
      </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    gripper = np.array([model.body(int(b)).name.startswith("gripper/") for b in model.geom_bodyid])
    env = SimpleNamespace(model=model, _safety=SimpleNamespace(gripper_geom=gripper, part_of_geom={}))
    return env, data


def test_opposing_contact_forces_cancel_in_tcp_meter():
    env, data = squeezed_box()
    rows, net = record.contacts(env, data)
    assert sum(c["force_norm_n"] for c in rows) > 1
    assert {c["name1"] for c in rows} == {"wall_left", "wall_right"}
    np.testing.assert_allclose(net, np.zeros(3), atol=1e-8)


def test_contact_inspection_does_not_change_integration_state():
    env, data = squeezed_box()
    flag = mujoco.mjtState.mjSTATE_INTEGRATION
    before = np.empty(mujoco.mj_stateSize(env.model, flag))
    after = before.copy()
    mujoco.mj_getState(env.model, data, before, flag)
    record.contacts(env, data)
    mujoco.mj_getState(env.model, data, after, flag)
    np.testing.assert_array_equal(before, after)


def test_contact_vector_contributions_sum_to_recorded_net():
    env, data = squeezed_box()
    data.qpos[0] = .001  # asymmetric contact, nonzero resultant
    mujoco.mj_forward(env.model, data)
    rows, net = record.contacts(env, data)
    assert np.linalg.norm(net) > 1
    np.testing.assert_allclose(sum((c["tcp_vector_n"] for c in rows), np.zeros(3)), net)
