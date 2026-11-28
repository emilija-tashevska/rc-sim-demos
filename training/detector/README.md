# Digital Twin detector

Only our generated scenes and labels are used. The generator reads engine geometry/assets, never an
organiser policy, expert trajectory, or another team's model. Python 3.11+; MuJoCo 4.0.1.

## Generate data first

```bash
python -m pip install mujoco==4.0.1 numpy opencv-python-headless pillow scipy
MUJOCO_GL=egl python training/detector/make_data.py --out /tmp/detector-data
```

On macOS omit `MUJOCO_GL=egl` and run with access to the desktop graphics session. Linux can use
`MUJOCO_GL=osmesa` if EGL is unavailable. The script builds `/tmp/rc_eval_engine` using the existing
builder and its pinned public asset revision, unless a render-capable copy already exists.
`--official /path/to/contestant-pack/engine` allows an existing official asset directory.

Default: 250 seeds × 4 tasks (2 public + 2 full-kit scenes) × 4 rooms × 5 views = **20,000 JPEGs**.
Views are the exact survey wrist pose, left, right, and two IK-solved wrist close-ups, with camera
centres 0.15–0.30 m above a part body centre. Image size is 640×360, JPEG quality 90. This is scene
generation by teleportation; the sampled arm configurations are not motion plans to execute.
All scenes get public-profile visual variation and explicit randomization of every part, including
clutter. Poses include lying, standing/on-edge and supported leaning bolts; locations mix the whole
table, reachable foreground, close clusters and fixture contacts. The settled orientation, not the
requested orientation, supplies the pose label. Unreachable close-up targets are resampled.

Smoke test all classes/rooms:

```bash
python training/detector/make_data.py --out /tmp/detector-smoke --seeds 2 --tasks kit_0 kit_1 --closeups 1
```

Each image has a JSON truth record (base-frame pose, camera pose, keypoints, visible pixels) and a
16-bit PNG instance mask. `seg.yaml` and `pose.yaml` reference separate YOLO label trees with shared
JPEGs. The segmentation labels have 13 exact size classes. The pose labels additionally encode
`__lying`, `__standing` or `__leaning`, allowing pose prediction without a third network.

Keypoints are bolt head centre then tip; nut centre then the midpoint of the most camera-right of
the six equivalent flats; washer centre then an unlabelled point. Interior centres use visibility 1,
out-of-frame points use 0. Nut yaw is only identifiable modulo 60°. YOLO exterior polygons cannot
represent ring holes; exact PNG masks preserve holes and occlusion for analysis. Disconnected
visible islands are joined by zero-width bridges, not convex hulls. All views/tasks/rooms sharing a
seed have the same deterministic 80/10/10 train/validation/test assignment. Output directories must
be fresh. `--native --tasks bolt_to_tray bolt_and_nut_to_fixture` preserves public reset poses for a
separate deployment-like evaluation set.

## Training and integration

The remaining entry points in this directory train, package, and evaluate the paired YOLO11 nano
models. Production GPU training is run by Emilija on Modal, not by the coding agent. No changes to
the existing perception, policy or insertion skills are required in this branch.
