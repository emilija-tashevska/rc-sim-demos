"""Evidence precedence, missing-data contract, codec and real MuJoCo replay checks."""
from __future__ import annotations

import base64
import json
from pathlib import Path
import sys
import zlib

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from training.scripts import classify_failures as cf


def record(**kw):
    return dict(task="example", seed=0, steps=1200, success=False, **kw)


@pytest.mark.parametrize("log,cause", [
    ("[scripted] plan (0/0 placed): (none)", "planner had no goal"),
    ("[scripted] plan (0/1 placed): (none)", "planner had no goal"),
    ("[scripted] plan (1/1 placed): (none)", "ran out of time"),
    ("[scripted] grasp missed (gripper 0.07); attempt 3/3", "grasp missed"),
    ("[scripted] grasp missed\n[scripted] grasp ok (gripper 0.4); placing", "ran out of time"),
    ("[scripted] hole skill: bolt released over bore_m24", "placed but not seated"),
    ("[scripted] hole skill: bolt released over bore_m24\n[scripted] pocket: holding the nut", "ran out of time"),
    ("[scripted] plan (0/1 placed): bolt M16 -> bore_m24", "ran out of time"),
])
def test_log_evidence_is_temporal_and_never_treats_size_guess_as_identity(log, cause):
    out = cf.diagnose(record(), log, [])
    assert out["cause"] == cause
    assert out["confidence"] in ("log", "inferred", "terminal only")


def test_stop_wins_and_short_crash_is_not_falsely_a_timeout():
    out = cf.diagnose(record(protective_stop={"limit": "speed:tcp"}), "grasp missed", [])
    assert out["cause"] == "protective stop"
    out = cf.diagnose(dict(task="bad", seed=0, steps=12, error="policy exception"), "", [])
    assert out["cause"] is None and out["confidence"] == "unresolved"
    assert cf.diagnose(dict(steps=100, step_budget=100), "", [])["cause"] == "ran out of time"
    # Merely exceeding the advisory act budget does not imply that it ended the run.
    assert cf.diagnose(dict(steps=90, over_act_budget=True), "", [])["cause"] is None


def trace(step, z, contact, moved=100, distance=50, cmd=0):
    return dict(step=step, position=[.5, -.2, z], lift_mm=(z-.02)*1000,
                moved_mm=moved, pad_contact=contact, command=cmd, grip_distance_mm=distance)


def replay(goal=None, **extra):
    g = dict(part="bolt", met=False, released=True, wrong_seat=None, distance_mm=200)
    g.update(goal or {})
    return dict(frames=[dict(step=1200, protective_stop=None, violations=[], order_ok=True, goals=[g])],
                traces={"bolt": [trace(10,.10,True), trace(20,.02,False)]},
                required_parts=["bolt"], support_parts=[], exact_order_history=True, **extra)


def test_lift_then_closed_command_fall_is_transit_drop_but_open_release_is_not():
    data = replay()
    assert cf.diagnose(record(), "", [], data)["cause"] == "dropped in transit"
    data["traces"]["bolt"][-1]["command"] = 1
    assert cf.diagnose(record(), "", [], data)["cause"] == "ran out of time"


def test_correct_part_wrong_seat_is_placement_and_decoy_occupancy_is_wrong_part():
    data = replay(dict(wrong_seat="bore_m24"))
    assert cf.diagnose(record(), "", [], data)["cause"] == "placed but not seated"
    data["frames"][-1]["violations"] = ["decoy large_bolt in bore_m24"]
    assert cf.diagnose(record(), "", [], data)["cause"] == "wrong part"


def test_uncarried_part_with_close_attempt_is_grasp_miss():
    data = replay()
    data["traces"]["bolt"] = [trace(10,.02,False,moved=0), trace(20,.02,False,moved=0)]
    assert cf.diagnose(record(), "", [], data)["cause"] == "grasp missed"
    # A supported base is not a mistakenly chosen goal part.
    data["traces"]["base"] = [trace(10,.1,True)]
    data["support_parts"] = ["base"]
    assert cf.diagnose(record(), "", [], data)["cause"] == "grasp missed"


def test_state_codec_rejects_wrong_shape_nonfinite_and_compression():
    original = np.array([.1,2.,3.], dtype="<f8")
    z = base64.b64encode(zlib.compress(original.tobytes())).decode()
    np.testing.assert_array_equal(cf.unpack_state(dict(state_z=z),3),original)
    for snapshot, size in [(dict(state_z=z),2), (dict(state=[np.nan]),1),
                           (dict(state_z="broken"),3), (dict(state=[1],state_spec="mjSTATE_QPOS"),1)]:
        with pytest.raises((ValueError,zlib.error)):
            cf.unpack_state(snapshot,size)


def test_journal_reads_nested_state_and_reports_corrupt_line(tmp_path):
    p=tmp_path/'test.jsonl'
    p.write_text('\n'.join([json.dumps(dict(type='start',task='x',seed=1)), '{bad',
        json.dumps(dict(type='engine_response',response=dict(simulator_state=dict(step=16,state_z='abc'))))]))
    meta,steps,states,commands,issues=cf.read_journal(p)
    assert meta['task']=='x' and list(states)==[16] and len(issues)==1


def test_score_only_suite_never_invents_offsets_or_misses_empty_logs(tmp_path):
    (tmp_path/'journals').mkdir()
    (tmp_path/'results.json').write_text(json.dumps(dict(episodes=[record(score=0)])))
    rows=cf.classify_suite(tmp_path,tmp_path/'out')
    assert rows[0]['cause']=='ran out of time'
    assert rows[0]['confidence']=='terminal only'
    assert rows[0]['goal_errors'] is None and not rows[0]['replayed']
    assert rows[0]['issues'] and 'Physical offsets unavailable' in (tmp_path/'out/failures.md').read_text()


def test_replay_restores_recorded_fixture_and_measures_errors(tmp_path):
    mj=cf.load_engine(REPO/'twin')
    from rc_engine.tasks.fixture import FixturePose,FIXTURE_SPEC,seats_for
    from training.scripts.record_scripted_eval import snapshot
    pack=REPO/'eval/hidden_suite'
    env=cf.make_replay_env('h01_m16_to_bore',0,'eval',pack)
    try:
        start=snapshot(env,1)
        pose=FixturePose(env.fixture_pose.x+.025,env.fixture_pose.y-.019,env.fixture_pose.yaw+.1)
        env.data.mocap_pos[env.fixture_mocap]=[pose.x,pose.y,0]
        env.data.mocap_quat[env.fixture_mocap]=pose.quat()
        env.seats=seats_for(FIXTURE_SPEC,pose)
        g=env.task.goals[0]
        p,q=env.seated_pose(g)
        env._set_part(env.data,g.part,p+[.004,0,.005],q)
        mj.mj_forward(env.model,env.data)
        env.step_count=100
        final=snapshot(env,1)
    finally:
        env.close()
    replayed=cf.replay_episode(dict(task='h01_m16_to_bore',seed=0,profile='eval'),{0:start,100:final},
                               {0:1,100:1},REPO/'twin',pack)
    g=replayed['frames'][-1]['goals'][0]
    errors={m['label'].split(' ',1)[1]:m['error'] for m in g['measures']}
    assert errors['position']==pytest.approx(4,abs=1e-7)
    assert errors['height']==pytest.approx(5,abs=1e-7)
    assert errors['tilt']==pytest.approx(0,abs=1e-5)
    assert cf.diagnose(dict(steps=100), '', [], replayed)['cause']=='placed but not seated'
    assert replayed['exact_order_history']
