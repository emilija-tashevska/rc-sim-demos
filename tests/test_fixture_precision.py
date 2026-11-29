import json
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
from PIL import Image

from policy.scripted import pocket_edges, skill_pocket
from policy.scripted.skill_hole import HoleRun


SCENES = Path(__file__).with_name("fixture_precision_scenes")


@pytest.mark.parametrize("scene", json.loads((SCENES / "scenes.json").read_text()), ids=lambda s: s["image"])
def test_visible_floor_model_locates_rendered_pocket(scene):
    rgb = np.asarray(Image.open(SCENES / scene["image"]).convert("RGB"))
    prior = skill_pocket.seat_pose(scene["fixture"], "hex_m30")
    result = pocket_edges.measure(rgb, scene["joints"], prior[:2], prior[2], "hex_m30")
    assert result is not None
    assert np.linalg.norm(np.asarray(result["xy"]) - scene["xy"]) < .0008


def test_pocket_fit_rejects_image_without_edges():
    scene = json.loads((SCENES / "scenes.json").read_text())[0]
    prior = skill_pocket.seat_pose(scene["fixture"], "hex_m30")
    assert pocket_edges.measure(np.zeros((360, 640, 3), np.uint8), scene["joints"],
                                prior[:2], prior[2], "hex_m30") is None


def test_short_laid_bolt_fragment_cannot_queue_grasp():
    fragment = dict(xy=[.63, -.30], length=.023, width=.016, hole=0.)
    policy = Mock(queue=[], fixture=[.55, 0., 0.])
    run = HoleRun(policy, dict(part=fragment, seat="bore_m16", reacquire=True))
    run.lay_xy = fragment["xy"]
    with patch.object(run, "_look_laid", return_value=True) as another_view, \
            patch("policy.scripted.skill_hole.plan_grasp") as grasp:
        run._grasp(fragment)
    another_view.assert_called_once_with(fragment["xy"])
    grasp.assert_not_called()


@pytest.mark.parametrize("seat,length,width", [("bore_m16", .06, .024), ("bore_m24", .085, .036),
                                               ("bore_m30", .119, .046)])
def test_laid_bolt_length_bounds_follow_its_known_size(seat, length, width):
    run = HoleRun(Mock(), dict(part={"length": length}, seat=seat))
    assert run._whole_laid(dict(length=length, width=width, cut=False))
    assert not run._whole_laid(dict(length=.4 * length, width=width, cut=False))


def test_small_m30_pocket_correction_is_used():
    policy = Mock(episode="episode", placed=1, fixture=[.55, 0., 0.])
    st = skill_pocket._State("episode")
    st.target, st.seat, st.look_q = {"kind": "nut_m30"}, "hex_m30", np.zeros(6)
    policy._pocket_state = st
    measurement = dict(xy=[.6, -.1], flat_yaw=0., shift=.0005, score=.8)
    with patch("policy.scripted.perception.view_settled", return_value=True), \
            patch("policy.scripted.skill_pocket._rgb"), \
            patch("policy.scripted.skill_pocket.measure_pocket", return_value=measurement), \
            patch("policy.scripted.skill_pocket._insert") as insert:
        skill_pocket._look_pocket_and_insert(policy, {}, np.zeros(6))
    insert.assert_called_once_with(policy, st, measurement["xy"])
