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

## Modal generation and training (Emilija runs these)

```bash
python -m pip install modal
modal run training/detector/make_data.py --run detector-v1 --seeds 250
DETECTOR_GPU=L40S modal run training/detector/train.py --run detector-v1 --epochs 30
modal volume get rc-detector-artifacts detector-v1/weights ./detector-weights
```

Generation fans out by seed, at most 16 CPU containers × 2 CPUs. Each seed gets all tasks and rooms;
the pinned render engine is built into the image once. Independent shards commit to the
`rc-detector-artifacts` volume, then merge into `detector-v1/data`. Completed shards can be reused by
repeating the command. Failed partial shards deliberately require removal or a new `--run`, so a
partial dataset cannot silently look complete. Use `--seeds 1` for a remote smoke only; training
requires nonempty train/val/test splits. The laptop should only render a small smoke set.

Training consumes the same volume by default. Alternatively pass `--dataset /local/detector-data`
to upload a complete dataset, or `--run another-name` to keep runs separate. Training uses one GPU (`DETECTOR_GPU`, default `A10G`; e.g. `L40S`),
Ultralytics **8.4.216** and torch **2.14.0**, with YOLO11n-seg (13 classes) followed by YOLO11n-pose
(39 kind/posture classes, 2 keypoints). Generic Ultralytics COCO pretraining is the default; use
`--no-pretrained` for random initialization. No organisers' or other teams' policy weights are used.
The models train sequentially, persist checkpoints after each save, and export fixed 384×640 FP32
ONNX graphs. Nut labels are camera-canonical, so geometric flip/rotation/mosaic augmentations are
disabled. `--resume` resumes an interrupted training checkpoint. The GPU is released before the
held-out CPU evaluation runs. A CPU p95 above 100 ms fails the deployment gate and preserves reports.

The `.pt` deployment filename is a **ZIP bundle** with `segment.onnx`, `pose.onnx`, and
`metadata.json` (class names, dimensions, hashes). It is not directly loadable with `YOLO('detector.pt')`.
`pack_models` writes an upload-ready `weights/` folder containing `detector.pt`. Upload the **contents**
of that folder to the Hugging Face model repo root, so the snapshot contains `/weights/detector.pt`
(no nested `weights/weights/` directory). Both ONNX graphs, names, physical dimensions and hashes
are embedded; no other detector files are required. `--out ./detector-weights` downloads this folder
after training and evaluation. The optional
PyTorch packaging backend is for debugging; default policy inference uses onnxruntime directly,
two CPU threads, and no torch/Ultralytics import. Models load lazily and are cached. RGB stays RGB
through the direct ONNX path; the optional Ultralytics path explicitly converts numpy inputs to BGR.

Integration for the teammate editing perception/policy:

```python
from . import detector, perception

parts = detector.detect(rgb, joint_pos)
if parts is None:
    parts = perception.detect_parts(rgb, joint_pos)
```

Test `is None`, not truthiness: `[]` is a successful empty detection. Missing, corrupt, incompatible,
or failed models return `None`; unpairable or uncertain keypoints also request fallback. No existing
perception, policy, planner or skill files are changed in this branch. `detect()` accepts wrist RGB
only, 640×360 uint8, six radians. All legacy keys are present, including `cut`; extra keys are `kind`
(exact catalogue size), `pose` (`lying`, `standing`, `leaning`) and `confidence`. Nut on-edge poses
map to `standing`. `hole` is the size's nominal geometric hole-area fraction for lying rings, since
exterior YOLO polygons fill the hole. Bolt endpoint projection fits known dimensions and tabletop
support; nuts use a posture-dependent centre plane. Elevated parts on the fixture or in the gripper
are outside that tabletop projection assumption and require a separate height-aware caller.

## Held-out evaluation

```bash
python training/detector/eval.py --data /tmp/detector-data --weights ./detector.pt --out /tmp/detector-eval
python training/detector/eval.py --data /tmp/detector-data --baseline-only --out /tmp/baseline-eval
python -m pytest training/detector/test_detector.py -q
```

`results.md` starts with the PR-ready table; `results.json` contains counts, denominators, hardware,
load/warm-up timing and the latency gate; `frames.jsonl` preserves individual detections/errors.
Test seeds are checked for overlap with train/validation across the full manifest. Position is
measured against true **body origin** XY, with one-to-one matching within 50 mm. Exact-size kind
accuracy is N/A for the scripted baseline, which has no kind output. Head-direction accuracy means
the correct half-plane (<90° error) for nonvertical bolts; nut yaw MAE is modulo 60° for flat nuts.
Missed/false detections and failed frames accompany accuracy to expose recall loss. Survey and
close-up results are separate: the baseline has a fixed survey gripper mask. Optional
`--include-sides` evaluates the learned detector using recorded true camera calibration, explicitly
separate from the wrist-only drop-in and without a scripted side-camera comparison.

For a second, deployment-like set use `make_data.py --native --tasks bolt_to_tray
bolt_and_nut_to_fixture` with fresh held-out seeds and a fresh output directory. The trained-model
accuracy table and production latency can only be filled after Emilija runs training; random-weight
contract tests are not evidence of detection quality.
