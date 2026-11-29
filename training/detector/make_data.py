"""Render our own fastener dataset; no policy/model/expert data is used.

python training/detector/make_data.py --out /tmp/detector-data
MUJOCO_GL=egl on Linux; macOS uses CGL (or MUJOCO_GL=glfw). Default: 20,000 images.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

# Modal may import this entrypoint as /root/<name>.py instead of its repository path.
_SOURCE = Path(__file__).resolve()
REPO = (_SOURCE.parents[2] if len(_SOURCE.parents) > 2
        and (_SOURCE.parents[2] / "policy").is_dir() else Path("/repo"))
SURVEY_Q = np.array([-2.907, -1.663, -1.732, -1.318, 1.571, 0.627])
ROOMS = ("workshop", "office", "industrial_bay", "real_cell")
POSTURES = ("lying", "standing", "leaning")
W, H = 640, 360


def split_for_seed(seed: int) -> str:
    # All tasks, rooms, cameras and augmentations of a seed stay together.
    bucket = int(hashlib.sha256(f"digital-twin-detector-v1:{seed}".encode()).hexdigest()[:8], 16) % 10
    return "test" if bucket == 0 else "val" if bucket == 1 else "train"


def polygon(mask: np.ndarray) -> np.ndarray:
    """One YOLO exterior polygon, with zero-width bridges between visible islands.

    YOLO polygons cannot encode interior holes; the exact mask is saved separately.
    Never convex-hull separate islands (that would label intervening clutter).
    """
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c[:, 0].astype(float) for c in contours if len(c) >= 3 and cv2.contourArea(c) > 0]
    if not contours:
        return np.empty((0, 2))
    merged = max(contours, key=len)
    remaining = [c for c in contours if c is not merged]
    for c in remaining:
        distances = ((merged[:, None] - c[None]) ** 2).sum(2)
        i, j = np.unravel_index(distances.argmin(), distances.shape)
        loop = np.concatenate([c[j:], c[:j + 1]])
        merged = np.concatenate([merged[:i + 1], loop, merged[i:]])
    return merged


def posture(kind: str, R: np.ndarray) -> str:
    vertical = abs(float(R[2, 0 if kind.startswith("bolt") else 2]))
    if kind.startswith("bolt"):
        return "standing" if vertical > math.cos(math.radians(15)) else "lying" if vertical < math.sin(math.radians(15)) else "leaning"
    return "lying" if vertical > math.cos(math.radians(15)) else "standing" if vertical < math.sin(math.radians(15)) else "leaning"


def engine_at(path: Path, official: Path | None = None):
    if path.exists() and not (path / "rc_engine/tasks/tabletop.py").is_file():
        raise RuntimeError(f"Refusing to overwrite existing non-engine directory: {path}")
    if not path.exists():
        cmd = [sys.executable, str(REPO / "training/scripts/build_eval_engine.py"), "--out", str(path)]
        if official:
            cmd += ["--official", str(official)]
        subprocess.run(cmd, check=True)
    sys.path.insert(0, str(path))
    sys.path.insert(0, str(REPO))


def make_envs(tasks):
    from rc_engine.tasks import make_env
    from rc_engine.tasks.tabletop import KIT, TASKS, TabletopEnv, TaskPart, Spawn
    for task in tasks:
        if task.startswith("kit_"):
            # Split the full kit across two scenes; include all sizes regardless of public-task coverage.
            group = int(task[-1])
            names = sorted(KIT)[group::2]
            parts = tuple(TaskPart(f"sample{i}", KIT[n], Spawn(xy=(0.43 + (i % 3) * .15, -.38 + (i // 3) * .14)))
                          for i, n in enumerate(names))
            base = TASKS["bolt_and_nut_to_fixture"]
            spec = replace(base, task_id=task, instruction="Inspect the fasteners.", instructions=(), parts=parts,
                           goals=(), decoys=(), variants=(), clutter=(), spawn_swap=False)
            yield task, TabletopEnv(spec)
        else:
            yield task, make_env(task)


def set_arm(env, q):
    import mujoco
    from rc_engine.embodiment import ARM_JOINTS
    for name, value in zip(ARM_JOINTS, q):
        jid = env.model.joint(name).id
        env.data.qpos[env.model.jnt_qposadr[jid]] = value
        env.data.qvel[env.model.jnt_dofadr[jid]] = 0
    env.data.ctrl[:6] = q
    mujoco.mj_forward(env.model, env.data)


def randomize(env, rng, settle_steps):
    """Explicitly move every part, including previously parked clutter, after reset.

    Mix whole-table coverage, reachable foreground, touching clusters, and fixture contacts.
    Engine geometry helpers supply physically supported standing/leaning poses, never policy actions.
    """
    import mujoco
    from rc_engine import cell
    from rc_engine.tasks.fixture import FIXTURE_SPEC, lean_face
    from rc_engine.tasks.variation import gap
    angle = math.radians(cell.TABLE["yaw_deg"])
    rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    half = np.array(cell.TABLE["size"]) / 2 - .09
    placed, requested = [], {}
    set_arm(env, SURVEY_Q)
    for name in rng.permutation(list(env.part_body)):
        tp = env._parts[name]
        p = tp.part
        desired = rng.choice(["lying", "standing", "leaning"], p=[.55, .25, .20]) if p.shape == "bolt" else rng.choice(["lying", "on_edge"], p=[.75, .25]) if p.shape == "nut" else "lying"
        for attempt in range(150):
            yaw = rng.uniform(-math.pi, math.pi)
            mode = rng.random()
            if mode < .30:
                xy = np.array(cell.TABLE["centre_xy"]) + rot @ rng.uniform(-half, half)
            elif mode < .65 or not placed:
                xy = rng.uniform([.35, -.52], [.98, .37])
            elif mode < .90:
                anchor = placed[int(rng.integers(len(placed)))][0]
                xy = anchor.pos[:2] + rng.normal(0, .055, 2)
            else:
                face, normal, span = lean_face(env.task.fixture_spec or FIXTURE_SPEC, env.fixture_pose,
                                              rng.uniform(-.08, .08))
                xy = face - normal * (p.footprint + .001)
            start = env._start(tp, desired, xy, yaw, env.fixture_pose, rng)
            shape = start.shape(p)
            local = (start.pos[:2] - np.array(cell.TABLE["centre_xy"])) @ rot
            if (np.abs(local) > half + .02).any():
                continue
            if desired != "leaning" and env.fixture_pose.distance(start.pos[:2]) < p.footprint + .0005:
                continue
            if any(gap(shape, other) < .0002 for _, other in placed):
                continue
            break
        else:
            raise RuntimeError(f"Could not place {name}; seed randomization failed")
        env._set_part(env.data, name, start.pos, start.quat)
        placed.append((start, shape))
        requested[name] = desired
    mujoco.mj_forward(env.model, env.data)
    for _ in range(settle_steps):
        mujoco.mj_step(env.model, env.data)
    set_arm(env, SURVEY_Q)
    return requested


def closeup(env, rng):
    from policy.scripted import geom, ik
    m, d = env.model, env.data
    base = m.body("base_link").id
    Rb, pb = d.xmat[base].reshape(3, 3), d.xpos[base]
    bodies = list(env.part_body.values())
    for _ in range(30):
        body = bodies[int(rng.integers(len(bodies)))]
        target = (d.xpos[body] - pb) @ Rb
        if target[2] < -.2:
            continue
        T = geom.wrist_camera(SURVEY_Q).copy()
        height = rng.uniform(.15, .30)
        optical = -T[:3, 2]
        T[:3, 3] = target - optical * height / -optical[2] + [rng.uniform(-.015, .015), rng.uniform(-.015, .015), 0]
        camera_to_gripper = np.linalg.inv(geom.wrist_camera(SURVEY_Q)) @ geom.gripperframe(SURVEY_Q)
        grip = T @ camera_to_gripper
        q = ik.solve(grip[:3, 3], grip[:3, :3], SURVEY_Q)
        if q is None:
            continue
        set_arm(env, q)
        actual = geom.wrist_camera(q)
        if np.linalg.norm(actual[:3, 3] - T[:3, 3]) > .002:
            continue
        # Reject penetrating robot/fixture/part contacts at capture; generation is not a robot trajectory.
        part_bodies = set(env.part_body.values()) | {m.body("fixture").id}
        if any(c.dist < -.001 and ((env._robot_geom[c.geom1] and m.geom_bodyid[c.geom2] in part_bodies)
                                   or (env._robot_geom[c.geom2] and m.geom_bodyid[c.geom1] in part_bodies)) for c in d.contact):
            continue
        return q, float(actual[2, 3] - target[2])
    raise RuntimeError("No reachable, collision-free close-up; retry with another seed")


def capture(env, camera, q, classes, pose_classes, min_pixels):
    import mujoco
    from policy.scripted import geom
    m, d = env.model, env.data
    renderer = env._renderer(W, H)
    renderer.disable_segmentation_rendering()
    renderer.update_scene(d, camera=camera)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
    rgb = renderer.render().copy()
    renderer.enable_segmentation_rendering()
    try:
        renderer.update_scene(d, camera=camera)
        seg = renderer.render().copy()
    finally:
        renderer.disable_segmentation_rendering()
    valid = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (seg[..., 0] >= 0)
    bodies = np.full((H, W), -1, dtype=int)
    bodies[valid] = m.geom_bodyid[seg[..., 0][valid]]
    base = m.body("base_link").id
    Rb, pb = d.xmat[base].reshape(3, 3), d.xpos[base]
    cid = m.camera(camera).id
    T = np.eye(4)
    T[:3, :3] = Rb.T @ d.cam_xmat[cid].reshape(3, 3)
    T[:3, 3] = (d.cam_xpos[cid] - pb) @ Rb
    focal = H / 2 / math.tan(math.radians(m.cam_fovy[cid]) / 2)
    objects, seg_lines, pose_lines = [], [], []
    instances = np.zeros((H, W), np.uint16)
    for name, body in env.part_body.items():
        p = env._parts[name].part
        mask = bodies == body
        if mask.sum() < min_pixels:
            continue
        poly = polygon(mask)
        if len(poly) < 3:
            continue
        R = Rb.T @ d.xmat[body].reshape(3, 3)
        centre = (d.xpos[body] - pb) @ Rb
        state = posture(p.part_id, R)
        if p.shape == "bolt":
            local = np.array([[p.head_local_x, 0, 0], [p.tip_x, 0, 0]])
        elif p.shape == "nut":
            # Pick a visually canonical flat: furthest right in this camera. Six equivalent
            # flats must not receive random body-frame labels under 60-degree symmetry.
            a = np.arange(6) * math.pi / 3
            flats = np.column_stack([np.cos(a), np.sin(a), np.zeros(6)]) * p.across_flats / 2
            candidates, _ = geom.project(T, focal, flats @ R.T + centre)
            local = np.stack([np.zeros(3), flats[np.argmax(candidates[:, 0])]])
        else:
            local = np.zeros((2, 3))
        world_points = local @ R.T + centre
        uv, depth = geom.project(T, focal, world_points)
        kpts = []
        for k, (point, z) in enumerate(zip(uv, depth)):
            inside = z > 0 and 0 <= point[0] < W and 0 <= point[1] < H
            v = 1 if inside and not (p.shape == "washer" and k == 1) else 0
            # Centres are inside the solid: v=1 denotes a labelled, potentially occluded point.
            kpts.extend([float(point[0] / W), float(point[1] / H), v] if v else [0, 0, 0])
        ys, xs = np.where(mask)
        box = [(xs.min() + xs.max() + 1) / (2 * W), (ys.min() + ys.max() + 1) / (2 * H),
               (xs.max() - xs.min() + 1) / W, (ys.max() - ys.min() + 1) / H]
        seg_lines.append(" ".join([str(classes.index(p.part_id)), *[f"{v:.7f}" for v in (poly / [W, H]).ravel()]]))
        pose_id = pose_classes.index(f"{p.part_id}__{state}")
        pose_lines.append(" ".join([str(pose_id), *[f"{v:.7f}" for v in [*box, *kpts]]]))
        iid = len(objects) + 1
        instances[mask] = iid
        objects.append({"instance": iid, "name": name, "kind": p.part_id, "pose": state,
                        "xy": centre[:2].tolist(), "centre": centre.tolist(), "R": R.tolist(),
                        "keypoints_base": world_points.tolist(), "keypoints": kpts, "pixels": int(mask.sum()),
                        "bbox": box, "head_yaw": float(math.atan2(R[1, 0], R[0, 0])),
                        "flat_yaw": float(math.atan2(R[1, 0], R[0, 0]))})
    return rgb, instances, seg_lines, pose_lines, objects, T.tolist(), focal


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--engine", type=Path, default=Path("/tmp/rc_eval_engine"))
    ap.add_argument("--official", type=Path)
    ap.add_argument("--seeds", type=int, default=250)
    ap.add_argument("--start-seed", type=int, default=0)
    ap.add_argument("--tasks", nargs="+", default=["bolt_to_tray", "bolt_and_nut_to_fixture", "kit_0", "kit_1"])
    ap.add_argument("--rooms", nargs="+", choices=ROOMS, default=list(ROOMS))
    ap.add_argument("--closeups", type=int, default=2)
    ap.add_argument("--settle-steps", type=int, default=100)
    ap.add_argument("--min-pixels", type=int, default=8)
    ap.add_argument("--native", action="store_true", help="Unmodified public reset poses, for deployment-like evaluation")
    args = ap.parse_args(argv)
    if args.seeds < 1 or args.closeups < 0:
        ap.error("seeds must be positive; closeups must be nonnegative")
    if sys.platform != "darwin":
        os.environ.setdefault("MUJOCO_GL", "egl")
    engine_at(args.engine.resolve(), args.official)
    from rc_engine.tasks.tabletop import KIT
    classes = sorted(KIT)
    pose_classes = [f"{c}__{p}" for c in classes for p in POSTURES]
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.jsonl").exists():
        raise SystemExit("Output already has a manifest; use a fresh output directory to avoid split/data contamination")
    for split in ("train", "val", "test"):
        for directory in ("images", "masks", "truth", "seg/labels", "pose/labels"):
            (out / directory / split).mkdir(parents=True, exist_ok=True)
        for task in ("seg", "pose"):
            (out / task / "images").mkdir(exist_ok=True)
            (out / task / "images" / split).symlink_to(Path("../../images") / split, target_is_directory=True)
    for task, names in (("seg", classes), ("pose", pose_classes)):
        # JSON is also YAML; relative path resolves from the explicit dataset YAML location.
        config = {"path": str(out / task), "train": "images/train", "val": "images/val", "test": "images/test", "names": names}
        if task == "pose":
            config.update(kpt_shape=[2, 3], flip_idx=[0, 1])
        (out / f"{task}.yaml").write_text(json.dumps(config, indent=2))
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    commit = os.environ.get("RC_DETECTOR_SOURCE_COMMIT", "unknown")
    if (REPO / ".git").exists():
        commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    config.update(classes=classes, pose_classes=pose_classes, format_version=1, source_commit=commit)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    counts, images = Counter(), 0
    with (out / "manifest.jsonl").open("w") as manifest:
        for task_index, (task, env) in enumerate(make_envs(args.tasks)):
            try:
                if not env.render:
                    raise RuntimeError("Engine has rendering stripped; use --engine pointing to a render-capable copy")
                for seed in range(args.start_seed, args.start_seed + args.seeds):
                    split = split_for_seed(seed)
                    for room_index, room in enumerate(args.rooms):
                        env.reset(seed, options={"profile": "public", "room": room})
                        if env._room_switch.shown != room:
                            raise RuntimeError(f"Missing room assets: requested {room}, shown {env._room_switch.shown}")
                        rng = np.random.default_rng(np.random.SeedSequence([seed, task_index, room_index, 713]))
                        requested = {} if args.native else randomize(env, rng, args.settle_steps)
                        views = [("wrist", "survey"), ("left", "side"), ("right", "side")] + [("wrist", f"close{i}") for i in range(args.closeups)]
                        for camera, view in views:
                            q, height = closeup(env, rng) if view.startswith("close") else (SURVEY_Q, None)
                            set_arm(env, q)
                            rgb, masks, seg, pose, objects, T, f = capture(env, camera, q, classes, pose_classes, args.min_pixels)
                            stem = f"{task}_s{seed:06d}_{room}_{camera}_{view}"
                            Image.fromarray(rgb).save(out / "images" / split / f"{stem}.jpg", quality=90)
                            Image.fromarray(masks).save(out / "masks" / split / f"{stem}.png")
                            for name, lines in (("seg", seg), ("pose", pose)):
                                (out / name / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                            record = {"image": f"images/{split}/{stem}.jpg", "mask": f"masks/{split}/{stem}.png",
                                      "truth": f"truth/{split}/{stem}.json", "split": split, "task": task,
                                      "seed": seed, "room": room, "camera": camera, "view": view}
                            truth = dict(record, joint_pos=q.tolist(), camera_to_base=T, focal=f, objects=objects,
                                         requested_poses=requested, closeup_height=height, native=args.native)
                            (out / record["truth"]).write_text(json.dumps(truth))
                            manifest.write(json.dumps(record) + "\n")
                            manifest.flush()
                            counts.update(f"{o['kind']}__{o['pose']}" for o in objects)
                            images += 1
                        print(f"{task} seed={seed} room={room} split={split} images={images}", flush=True)
            finally:
                env.close()
    (out / "summary.json").write_text(json.dumps({"images": images, "objects": dict(counts)}, indent=2))
    print(f"Done: {images} images in {out}", flush=True)


if __name__ == "__main__":
    main()
else:
    # Optional dependency: plain `python make_data.py` requires no Modal installation.
    try:
        import modal
    except ImportError:
        app = None
    else:
        app = modal.App("digital-twin-detector-data")
        data_volume = modal.Volume.from_name("rc-detector-artifacts", create_if_missing=True)
        data_image = (
            modal.Image.debian_slim(python_version="3.11")
            .apt_install("git", "libegl1", "libgl1", "libgles2", "libegl-mesa0", "libgl1-mesa-dri")
            .pip_install("mujoco==4.0.1", "numpy", "opencv-python-headless", "pillow", "scipy")
            .env({"MUJOCO_GL": "egl", "PYTHONUNBUFFERED": "1", "LP_NUM_THREADS": "2"})
            .add_local_dir(str(REPO / "twin"), "/repo/twin", copy=True)
            .add_local_file(str(REPO / "training/scripts/build_eval_engine.py"), "/repo/training/scripts/build_eval_engine.py", copy=True)
            # Clone/build once into the image; workers do not repeatedly fetch the asset repo.
            .run_commands("python /repo/training/scripts/build_eval_engine.py --out /engine")
            .add_local_dir(str(REPO / "policy"), "/repo/policy", ignore=["**/__pycache__/**"])
            .add_local_dir(str(REPO / "training/detector"), "/repo/training/detector", ignore=["**/__pycache__/**"])
        )

        @app.function(image=data_image, cpu=2, memory=8192, timeout=3600, max_containers=16,
                      volumes={"/artifacts": data_volume})
        def generate_seed(seed: int, run: str):
            root = Path("/artifacts") / run / "shards" / f"seed{seed:06d}"
            if not (root / "summary.json").is_file():
                if root.exists():
                    raise RuntimeError(f"Incomplete shard {root}; use a new run name or remove that shard before retrying")
                subprocess.run([sys.executable, "/repo/training/detector/make_data.py", "--engine", "/engine",
                                "--out", str(root), "--start-seed", str(seed), "--seeds", "1"], check=True)
            data_volume.commit()
            return seed

        @app.function(image=data_image, cpu=2, memory=4096, timeout=3600, volumes={"/artifacts": data_volume})
        def merge_shards(run: str, seeds: int):
            data_volume.reload()
            parent = Path("/artifacts") / run
            out = parent / "data"
            if (out / "summary.json").exists():
                config = json.loads((out / "config.json").read_text())
                if config["seeds"] != seeds:
                    raise ValueError("Existing dataset has a different seed count; choose a new --run")
                return str(out)
            out.mkdir(parents=True, exist_ok=True)
            records, counts = [], Counter()
            for seed in range(seeds):
                shard = parent / "shards" / f"seed{seed:06d}"
                summary = json.loads((shard / "summary.json").read_text())
                entries = [json.loads(line) for line in (shard / "manifest.jsonl").read_text().splitlines()]
                if summary["images"] != len(entries):
                    raise ValueError(f"Incomplete shard {seed}")
                records.extend(entries)
                counts.update(summary["objects"])
                for entry in entries:
                    stem = Path(entry["image"]).stem
                    paths = [entry["image"], entry["truth"], entry["mask"],
                             f"seg/labels/{entry['split']}/{stem}.txt", f"pose/labels/{entry['split']}/{stem}.txt"]
                    for relative in paths:
                        dst = out / relative
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(shard / relative, dst)
            first = parent / "shards/seed000000"
            config = json.loads((first / "config.json").read_text())
            config.update(seeds=seeds, start_seed=0, out=str(out), backend="modal-seed-fanout")
            (out / "config.json").write_text(json.dumps(config, indent=2))
            for task in ("seg", "pose"):
                spec = json.loads((first / f"{task}.yaml").read_text())
                spec["path"] = str(out / task)
                (out / f"{task}.yaml").write_text(json.dumps(spec, indent=2))
                for split in ("train", "val", "test"):
                    (out / "images" / split).mkdir(parents=True, exist_ok=True)
                    link = out / task / "images" / split
                    link.parent.mkdir(parents=True, exist_ok=True)
                    if not link.is_symlink():
                        link.symlink_to(Path("../../images") / split, target_is_directory=True)
            (out / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
            (out / "summary.json").write_text(json.dumps({"images": len(records), "objects": dict(counts)}, indent=2))
            data_volume.commit()
            return str(out)

        @app.local_entrypoint()
        def modal_main(run: str = "detector-v1", seeds: int = 250):
            import re
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", run) or seeds < 1:
                raise ValueError("Use a simple --run name and a positive --seeds")
            for seed in generate_seed.map(range(seeds), kwargs={"run": run}, order_outputs=False):
                print(f"Completed seed {seed}", flush=True)
            print(f"Dataset: {merge_shards.remote(run, seeds)}", flush=True)
