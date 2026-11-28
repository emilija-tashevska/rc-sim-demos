"""Render close-up seat validation data; no policy state or truth reaches the estimator.

MUJOCO_GL=cgl python training/seat_refine/render.py --engine /path/to/engine --out /tmp/seat-data
Default: 48 JPEGs (2 randomized poses x 4 rooms x all 6 seats). Use --check-poses without GL.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from policy.scripted import geom, ik

ROOMS = ("workshop", "office", "industrial_bay", "real_cell")
SURVEY_Q = np.array([-2.907, -1.663, -1.732, -1.318, 1.571, .627])


def camera_joints(xy, z, height, yaw, q0=SURVEY_Q, pixel=(320, 180)):
    """IK for the optical axis, which is tilted relative to the gripper approach."""
    c, s = math.cos(yaw), math.sin(yaw)
    camera = np.eye(4)
    camera[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]  # optical -z points down
    offset = np.array([(pixel[0] - 320) / geom.focal("wrist"),
                       -(pixel[1] - 180) / geom.focal("wrist")]) * height
    camera[:3, 3] = [*(np.asarray(xy) - camera[:2, :2] @ offset), z + height]
    cam_to_grip = np.linalg.inv(np.asarray(geom.G()["tool0_to_wrist_cam"])) @ np.asarray(geom.G()["tool0_to_gripperframe"])
    grip = camera @ cam_to_grip
    q = ik.solve(grip[:3, 3], grip[:3, :3], q0, iters=200, tol=1e-7)
    if q is None or np.max(np.abs(geom.wrist_camera(q) - camera)) > 1e-5:
        raise RuntimeError("Close-up camera IK failed")
    return q


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--poses", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1701)
    ap.add_argument("--check-poses", action="store_true")
    args = ap.parse_args()
    if not (args.engine / "rc_engine/assets/rooms").is_dir():
        raise ValueError("Use a render-capable engine with room assets")
    sys.path.insert(0, str(args.engine.resolve()))
    import mujoco
    from rc_engine.tasks import make_env
    from rc_engine.embodiment import ARM_JOINTS
    from rc_engine.tasks.fixture import FIXTURE_ORIGIN, NOMINAL_YAW, FixturePose, seats_for, FIXTURE_SPEC
    if not args.check_poses:
        args.out.mkdir(parents=True, exist_ok=False)
    records = []
    env = make_env("bolt_and_nut_to_fixture")
    # Avoid rendering unused goal/side images on reset. _grab below renders only the 48 requested images.
    env.render = False
    try:
        for room_i, room in enumerate(ROOMS):
            for pose_i in range(args.poses):
                seed = args.seed + room_i * 1000 + pose_i
                rng = np.random.default_rng(seed)
                env.reset(seed, options={"profile": "public", "room": room})
                if env._room_switch.shown != room:
                    raise RuntimeError(f"Missing room assets: {room}")
                m, d = env.model, env.data
                offset = rng.uniform(-.05, .05, 2)
                pose = FixturePose(*(np.array(FIXTURE_ORIGIN[:2]) + offset),
                                   NOMINAL_YAW + rng.uniform(-math.radians(25), math.radians(25)))
                d.mocap_pos[env.fixture_mocap] = [pose.x, pose.y, 0]
                d.mocap_quat[env.fixture_mocap] = pose.quat()
                # Empty openings: inspect before insertion. Move scene parts away, leaving robot/shadows intact.
                for i, name in enumerate(env.part_body):
                    env._set_part(d, name, np.array([.9, -.65 - i * .08, .02]), np.array([1., 0, 0, 0]))
                seats = seats_for(FIXTURE_SPEC, pose)
                fixture = np.array([pose.x, pose.y, pose.yaw])
                prior = fixture + np.r_[rng.normal(0, .003, 2), rng.normal(0, math.radians(1.5))]
                for seat_i, (name, seat) in enumerate((n, s) for n, s in seats.items() if n != "tray"):
                    height = (.15, .20, .25)[(seat_i + pose_i + room_i) % 3]
                    # Keep the named opening above the fingers in the wrist image.
                    # The wrist bracket places the pads ~225 mm below the optical centre.
                    jitter = rng.uniform(-.004, .004, 2)
                    q = camera_joints(np.array(seat.xy) + jitter, seat.top_z - .187, height,
                                      -math.pi / 2 + rng.uniform(-.30, .30), pixel=(320, 100))
                    for j, value in zip(ARM_JOINTS, q):
                        d.qpos[m.jnt_qposadr[m.joint(j).id]] = value
                    d.ctrl[:6] = q
                    d.qvel[:] = 0
                    mujoco.mj_forward(m, d)
                    camera_id = m.camera("wrist").id
                    actual = np.eye(4)
                    actual[:3, :3] = d.cam_xmat[camera_id].reshape(3, 3)
                    actual[:3, 3] = d.cam_xpos[camera_id] - [0, 0, .187]
                    assert np.max(np.abs(actual - geom.wrist_camera(q))) < 1e-5
                    assert abs(m.cam_fovy[camera_id] - geom.G()["cameras"]["wrist"]["fovy_deg"]) < 1e-8
                    stem = f"{room}_{seed}_{name}"
                    record = dict(image=stem + ".jpg", room=room, seed=seed, seat=name,
                                  joint_pos=q.tolist(), fixture_pose=fixture.tolist(), prior=prior.tolist(),
                                  truth=[*seat.xy, seat.flat_normal_yaw if name.startswith("hex") else pose.yaw],
                                  top_z=seat.top_z - .187, camera_height=height,
                                  fixture_offset=offset.tolist(), fixture_yaw_offset=pose.yaw - NOMINAL_YAW)
                    if not args.check_poses:
                        Image.fromarray(env._grab(d, "wrist", (640, 360))).save(args.out / record["image"], quality=90)
                    records.append(record)
                print(f"{room} seed={seed}: {len(records)} views {'checked' if args.check_poses else 'rendered'}", flush=True)
    finally:
        env.close()
    if not args.check_poses:
        (args.out / "manifest.json").write_text(json.dumps(records, indent=2))
        protocol = {"description": "Fixture translation is sampled uniformly within ±50 mm per axis and yaw within ±25° of nominal. "
                    "Each image uses a noisy fixture prior (3 mm axis-wise Gaussian translation, 1.5° yaw). "
                    "Camera heights are 150/200/250 mm above the top face, optical axis vertical, target near (320,100). "
                    "Images are 640×360, JPEG quality 90. Openings are empty; the real arm and its shadows remain. "
                    "Lighting uses the public profile. This is a localization test, not an insertion trial.",
                    "seed": args.seed, "poses_per_room": args.poses, "images": len(records)}
        (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2))
    print(f"Done: {len(records)} views; {'IK only' if args.check_poses else args.out}")


if __name__ == "__main__":
    main()
