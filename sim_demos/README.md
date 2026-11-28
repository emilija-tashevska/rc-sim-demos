# sim_demos: scripted demonstrations in the official engine

A privileged scripted controller runs in the organisers' judging simulator (`engine/rc_engine` from the contestant
pack). It writes a LeRobot dataset in **exactly** the format of `w3joe/reality-check-dataset` (revision `v3.0`), so
the two can be trained on together without changes.

- **Planning** reads the true part and seat poses from MuJoCo (`env.part_pose`, `env.seats`).
- **Motion** only goes through `env.step(JointDelta(...))` at 20 Hz, from the engine's home pose:
  - each joint increment is ≤ 0.05 rad,
  - the gripper target is in [0, 1].
- **Recording** keeps only what the policy sees when judged:
  - the three camera images, JPEG-encoded exactly as the engine's `/act` observation (q90, 4:4:4) and decoded again,
  - proprio,
  - the instruction.
- **Filtering:** an episode is kept only if the engine's own evaluation marks it `success` and `done`.

## Format (identical `features` to w3joe/reality-check-dataset@v3.0)
| key | dtype / shape | meaning |
|---|---|---|
| `observation.state` | float32[7] | proprio `joint_pos` (6, rad: shoulder pan, shoulder lift, elbow, wrist 1-3) + proprio `gripper` (0 closed, 1 open) |
| `observation.velocity` | float32[6] | proprio `joint_vel` |
| `action` | float32[7] | the **next** step's measured `joint_pos` (6, absolute rad) + this step's gripper command (0 closed, 1 open) |
| `next.done` | bool[1] | true on the episode's last frame |
| `observation.images.{left,right,wrist}` | video 360×640×3 | h264, yuv420p, g=2, crf=18, preset veryfast (the w3joe settings) |
| `task` | string | the engine's instruction for that seed, or for a seeded ~30% of episodes our paraphrase (by kind, size or position) |

The dataset is LeRobot `v3.0`, written with lerobot==0.7.0 `LeRobotDataset.create`, at fps 20 with
`robot_type ur12e_robotiq_2f140`.

The sidecar `meta/sim_episodes.json` lists one row per episode:
- `seed`, `task_id`
- `steps`, `quality` (Q), `quality_limit`
- `room`, `variant`, `part_id`
- `task`, `engine_instruction`, `instruction_source`

`attempts.jsonl` in each raw folder logs every attempted seed, including failures.

## Run
```sh
PACK=/path/to/reality-check-practice           # newest pack (zip, PUBLISHED_FROM f864e36 or later); engine/ is the judging simulator
export MUJOCO_GL=egl PYTHONPATH=$PACK/engine:sim_demos
python sim_demos/generate.py --task bolt_to_tray --seeds 0:240 --workers 6 --out /data/raw-tray      # plan + record
python sim_demos/build_dataset.py --raw /data/raw-tray --root /data/ds --repo-id ORG/NAME            # LeRobot dataset
python sim_demos/sample_videos.py /data/samples /data/raw-tray/bolt_to_tray_000002.pkl              # 3-view mp4
```
Dependencies: the engine's own (mujoco, numpy, pillow) plus `lerobot[dataset]==0.7.0`.

Each seed runs twice:
1. A blind pass (no rendering, ~0.2 s) finds a legal action sequence that the engine grades as a success.
2. A rendered replay of the same actions records the frames (~0.25 s per step on CPU).
   The replay is re-graded, and the episode is kept only if it succeeds again.

## Layout
- `rcdemo/arm.py`: damped-least-squares IK on the engine's own MuJoCo model, kinematic collision checks of the arm
  against the table/fixture, and legal joint-space and straight-line Cartesian moves.
- `rcdemo/tray.py`: the `bolt_to_tray` planner. Lying bolts and washers use a top-down grasp. Standing bolts are set
  upright in the tray and tipped over along it.
- `rcdemo/record.py`: two-pass capture, and the JPEG round trip matching `rc_engine.schema._jpeg_b64`.
- `rcdemo/paraphrase.py`: instruction paraphrases. Positions are in the robot base frame: "left" is +y, and
  "farther from the robot" is +x.
