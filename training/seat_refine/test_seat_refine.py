"""Geometry, raster-centre, yaw convention, and failure-contract checks."""
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from policy.scripted import geom, seat_refine
from training.seat_refine.render import camera_joints


def synthetic(name, height=.2, fixture=(.59, .01, -1.22)):
    seat = geom.G()["seats_in_fixture_frame"][name]
    truth = seat_refine._prior(seat, fixture)
    q = camera_joints(truth[:2] + [.003, -.002], seat['top_z'], height, -1.44)
    T, f = geom.wrist_camera(q), geom.focal("wrist")
    # Four-by-four pixel integration, evaluated in the mouth's world plane.
    yy, xx = np.indices((360*4, 640*4), dtype=np.float32)
    uv = np.column_stack(((xx.ravel()+.5)/4, (yy.ravel()+.5)/4))
    xy = geom.to_plane(T, f, uv, seat['top_z'])[:, :2] - truth[:2]
    if name.startswith('bore'):
        inside = np.linalg.norm(xy, axis=1) < seat['diameter']/2 + seat['chamfer']
    else:
        a = truth[2] + np.arange(6)*math.pi/3
        normals = np.column_stack((np.cos(a), np.sin(a)))
        inside = (xy @ normals.T).max(axis=1) < seat['across_flats']/2 + seat['chamfer']
    mask = inside.reshape(1440, 2560).astype(np.float32)
    mask = cv2.resize(mask, (640, 360), interpolation=cv2.INTER_AREA)
    rgb = np.rint(np.array([50, 215, 230]) - mask[..., None]*[35, 140, 145]).astype(np.uint8)
    # Real observation compression, not a lossless synthetic-only contract.
    encoded = cv2.imencode('.jpg', rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
    rgb = cv2.imdecode(encoded, cv2.IMREAD_COLOR)[..., ::-1].copy()
    return rgb, q, truth


@pytest.mark.parametrize('name', ['bore_m16', 'bore_m24', 'bore_m30', 'hex_m24', 'hex_m30', 'hex_m36'])
@pytest.mark.parametrize('height', [.15, .25])
def test_subpixel_geometry_and_hex_flat_normal(name, height):
    fixture = np.array([.59, .01, -1.22])
    rgb, q, truth = synthetic(name, height, fixture)
    prior = fixture + [.004, -.003, math.radians(2)]
    answer = seat_refine.refine_seat(rgb, q, name, prior)
    assert answer is not None
    assert np.linalg.norm(np.array(answer[:2]) - truth[:2]) < .00025
    if name.startswith('hex'):
        assert abs((answer[2]-truth[2]+math.pi/6) % (math.pi/3)-math.pi/6) < math.radians(.4)
    else:
        assert answer[2] == prior[2]  # round bore has no observable yaw


def test_uncertain_and_bad_inputs_return_none():
    fixture = [.59, .01, -1.22]
    rgb, q, _ = synthetic('hex_m24')
    assert seat_refine.refine_seat(np.zeros_like(rgb), q, 'hex_m24', fixture) is None
    assert seat_refine.refine_seat(np.full_like(rgb, 255), q, 'hex_m24', fixture) is None
    assert seat_refine.refine_seat(rgb, q, 'tray', fixture) is None
    assert seat_refine.refine_seat(rgb, q, 'unknown', fixture) is None
    assert seat_refine.refine_seat(rgb, [float('nan')]*6, 'hex_m24', fixture) is None
    assert seat_refine.refine_seat(rgb, q, 'hex_m24', None) is None
    assert seat_refine.refine_seat(rgb, q, 'hex_m24', [0, 0, 0]) is None
    # A cropped-away opening must not return the nominal pose as a measurement.
    rgb[80:290, 220:430] = 0
    assert seat_refine.refine_seat(rgb, q, 'hex_m24', fixture) is None


@pytest.mark.parametrize('failure', [None, 'inconsistent_neighbours', 'covered_target'])
def test_neighbour_registration_requires_agreement_and_visible_recess(monkeypatch, failure):
    fixture = np.array([.59, .01, -1.22])
    rgb, q, truth = synthetic('bore_m16', .25, fixture)
    prior = fixture + [.004, -.003, math.radians(2)]

    def measurements(image, joints, name, guess):
        if name not in ('bore_m24', 'bore_m30'):
            return None
        point = seat_refine._prior(geom.G()['seats_in_fixture_frame'][name], fixture)
        if failure == 'inconsistent_neighbours' and name == 'bore_m30':
            # A 3 mm separation error cannot be explained by a rigid fixture.
            delta = point[:2] - seat_refine._prior(
                geom.G()['seats_in_fixture_frame']['bore_m24'], fixture)[:2]
            point[:2] += .003 * delta / np.linalg.norm(delta)
        return tuple(point)

    monkeypatch.setattr(seat_refine, '_direct', measurements)
    if failure == 'covered_target':
        rgb[80:290, 220:430] = 0
    result = seat_refine.refine_seat(rgb, q, 'bore_m16', prior)
    if failure is None:
        assert result is not None
        assert np.linalg.norm(np.asarray(result[:2]) - truth[:2]) < 1e-9
        assert result[2] == prior[2]
    else:
        assert result is None


def test_report_counts_rejections_and_handles_missing_seat_types(tmp_path, monkeypatch):
    import json
    from PIL import Image
    from training.seat_refine.eval import evaluate
    data, out = tmp_path/'data', tmp_path/'results'
    data.mkdir()
    Image.fromarray(np.zeros((360, 640, 3), np.uint8)).save(data/'blank.jpg')
    fixture = [.59, .01, -1.22]
    truth = seat_refine._prior(geom.G()['seats_in_fixture_frame']['bore_m16'], fixture)
    record = dict(image='blank.jpg', room='workshop', seed=1, seat='bore_m16',
                  prior=fixture, truth=truth.tolist(), joint_pos=[-2.907,-1.663,-1.732,-1.318,1.571,.627], top_z=-.072)
    (data/'manifest.json').write_text(json.dumps([record]))
    monkeypatch.setattr(seat_refine, 'refine_seat', lambda *args: None)
    groups = evaluate(data, out)
    assert groups[0]['n'] == 1 and groups[0]['accepted'] == 0
    assert groups[0]['within_half_mm'] == 0 and groups[0]['median_mm'] is None
    assert 'NaN' not in (out/'results.json').read_text()
    assert 'Protocol not recorded' in (out/'results.md').read_text()
