| Pack / size | Seed | Room | First placement contact, step.substep | Outcome / last step | TCP force (N) | Gripper body contacting fixture |
|---|---:|---|---:|---|---:|---|
| u06 / M16 | 0 | office | 474.8 | Force stop / 484 | 156.326 | right coupler |
| u06 / M16 | 1 | real_cell | 452.8 | Force stop / 456 | 158.895 | left spring link |
| u06 / M16 | 2 | industrial_bay | 457.9 | Force stop / 461 | 155.147 | left spring link |
| u06 / M16 | 3 | workshop | 446.2 | Force stop / 453 | 160.215 | right and left spring links |
| u07 / M24 | 0 | office | — | Timeout / 1200 | 4.425 peak | No head-down placement reached |
| u07 / M24 | 1 | real_cell | 724.7 | Force stop / 731 | 160.955 | left spring link |
| u07 / M24 | 2 | industrial_bay | 794.9 | Force stop / 801 | 159.242 | left spring link |
| u07 / M24 | 3 | workshop | 913.0 | Force stop / 928 | 151.964 | right and left spring links |
| h14 / M30 control | 0 | office | 631.9 | **Pass / 657; score 83.691** | 41.358 peak at 653 | right coupler |

Steps are completed 50 ms control steps, matching the engine's protective-stop report. Substeps are zero-based indices 0–9, each 5 ms. Contact onset refers to the head-down placement descent. The force column is the engine's **control-step mean** TCP force at the stop, or its peak control-step mean for non-stopped episodes. An instantaneous substep can exceed 150 N earlier without triggering the mean-force limit. These are local end-to-end reproductions, not newly judged results.

All eight requested u06/u07 episodes fail: seven force stops and one earlier timeout. **The placement stops are caused by gripper linkage collision with the raised cyan fixture block.** Contact occurs on its approximately 115 mm-high top surface, while the tray floor is at world z = 4 mm. The gripper remains commanded closed at every force stop. The held bolt's outer head-face centre is still 71–104 mm above the tray floor.

The M30 control also touches the block. It opens at step 650 and passes at 657 before reaching the force threshold; success here does not demonstrate a collision-free approach.

## Exact contacts

These pairs come from replaying the original actions from saved `mjSTATE_INTEGRATION` states and inspecting every physics substep. Names such as `fixture_box_81` are the engine's collision geoms on body `fixture`. The gripper collision geoms are unnamed, so both their body and mesh were resolved; they are coupler/spring-link meshes, rather than finger-pad geoms. Numeric geom IDs depend on the task's model.

| Episode | Gripper body (collision geom ID) | Fixture geoms seen from first contact through stop | Head-face centre above tray floor at stop (mm) |
|---|---|---|---:|
| M16 s0 | `gripper/right_coupler` (116) | `fixture_box_81`, `83`, `86` | 101.856 |
| M16 s1 | `gripper/left_spring_link` (128) | `fixture_box_81`, `82`, `84` | 102.345 |
| M16 s2 | `gripper/left_spring_link` (128) | `fixture_box_81`, `82`, `84` | 103.978 |
| M16 s3 | `gripper/right_spring_link` (118); `gripper/left_spring_link` (128) | right: `fixture_box_90`; left: `81`, `83`, `86` | 102.846 |
| M24 s1 | `gripper/left_spring_link` (129) | `fixture_box_81`, `82`, `84` | 80.151 |
| M24 s2 | `gripper/left_spring_link` (129) | `fixture_box_81`, `82`, `84`, `87` | 79.857 |
| M24 s3 | `gripper/right_spring_link` (119); `gripper/left_spring_link` (129) | right: `fixture_box_90`; left: `81`, `83` | 70.861 |

For M16 s0, first contact is right coupler against `fixture_box_81` at step 474, substep 8, world position `(0.648464, 0.085317, 0.114453)` m. The force mean rises from 27.0 N at 474 to 144.8 N at 483, then 156.3 N at 484. At the stop, a coupler/box-81 contact has about 0.429 mm penetration.

For M24 s1, first contact is left spring link against `fixture_box_82` at step 724, substep 7, world position `(0.487647, -0.031174, 0.114990)` m. It stops seven control steps later at 731. For both seed-3 episodes, the right spring link touches box 90 first; the left spring link also contacts the top before the stop.

The M30 control first touches box 83 at step 631, substep 9. Its recorded contact window includes the right coupler against boxes 83, 86, 90 and `fixture_piece_17`. Peak mean force is 41.358 N at 653; contact remains at success step 657, with a 37.527 N mean.

TCP force is the norm of the **vector sum** of external forces on the gripper. Opposing pad forces on the held bolt largely cancel. Adding their scalar magnitudes would wrongly implicate normal grasp pressure. The contact-derived resultant matches the original safety meter at every inspected substep.

![M16 seed 0, step 484: right coupler on fixture top](m16-s0-stop.png)

![M24 seed 1, step 731: left spring link on fixture top](m24-s1-stop.png)

## Why this trajectory collides

In the pinned `policy/scripted/skill_hole.py`, `plan_tray_stand` (lines 1053–1092) computes the release height from bolt length, head thickness, the near-tip grasp offset and tray floor:

```python
below = length + head_height - at_tip
z_rel = TRAY_FLOOR_Z + STAND_DROP + below
```

The actual constants are `STAND_FROM_TIP = 0.018` m and `STAND_DROP = 0.020` m. With the final 18 mm near-tip grasp, the nominal grasp-point release heights in world coordinates are 66.0 mm for M16, 91.0 mm for M24 and 124.7 mm for M30. These are grasp-point heights, not flange heights; the planner also offsets the gripper frame by the measured grasp depth and orientation.

The heading search accepts the first path that passes IK and `_chain` (lines 404–419). `_chain` checks `policy.safety.inside`: joint-origin safety-box and joint-range constraints. It does not check the whole gripper's collision geometry against the fixture. The selected orientation puts a coupler or spring link over the tall block, and the queued descent continues after that linkage meets its top. Physical motion is obstructed while position targets continue downward, increasing contact load until the 150 N mean-force limit trips.

M16 and M24 demand nominal release points 58.7 mm and 33.7 mm lower than M30. The M30 control releases at its higher target before contact load exceeds the limit. This comparison supports the clearance diagnosis, but is not an intervention isolating bolt length: grasp width, selected pose and carry speed also differ by size. A repair should validate the entire gripper's fixture clearance for each heading and descent, then rerun all sizes. This PR changes no policy code.

## M24 seed 0 fails before placement

The bolt starts leaning. At step 209 the policy reports holding it upright and begins laying it down. At 298 it finds the laid bolt; at 353 the tip-grasp probe instead grasps the M24 head, reverses its head-direction estimate, and retries toward the supposed tip. At 479 the gripper closes on nothing. At 536 the laid bolt is no longer found near the retry position. By 643 the planner has no target and at 644 declines further retry. The episode times out at 1200 with score 0 and peak mean force 4.425 N. This case never reaches the head-down placement path. The complete step-prefixed policy log is included.

## Inputs and reproduction

Policy: `emilija/integrate7` at `1840425e2e913e6df72ceeb02453f39c25b3553b`. Packs/profile: `emilija/hidden-hunt` at `e079ed7a5bb4f14a7e71e20dec4c08690c9a937c`. These commit objects were read from the local team repository; the policy branch was not on the remote when tested. Exact input packs and the hunt eval profile are in `inputs/`. No pose overrides were applied. Seeds 0–3 exercise all four rooms.

The engine was the contestant-pack engine with MuJoCo 4.0.1, native CGL rendering, 640×360 JPEG quality 90 observations, `RC_SAFETY_STOP=enforce`, and a 60 s cumulative policy-act budget. All nine runs stayed within that act budget and had no policy exception. The optional VLM was unavailable locally (no weights/GPU), so these results use the policy's normal CPU fallback. The engine Python-source and profile hashes are in `results.json`; engine assets must match the contestant pack as well.

To regenerate all eight requested episodes, use a repository containing both pinned commits:

```sh
export MUJOCO_GL=cgl  # use egl on headless Linux
export RC_SAFETY_STOP=enforce
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python training/scripts/repro_standing_tray.py \
  --engine /path/to/contestant-pack/engine \
  --repo /path/to/team/repository \
  --out /tmp/standing-tray-repros
```

For the M30 control, use the same command with a different output directory and `--tasks h14_bolt_standing_in_tray --seeds 0`. Outputs must be new directories. The recorder archives the two pinned revisions separately, then loads the policy unchanged in a fresh process per episode. Simulator truth is recorded by the harness and never passed to the policy. Add `--trace-contacts` for complete contact traces; ordinary runs already retain every control-step physics state and the original actions for later replay.

The compact `evidence/` bundles contain selected original states and action chunks around first contact and the stop/peak. They can reproduce a collision directly with the contestant engine, **without the policy commit or model weights**:

```sh
MUJOCO_GL=cgl RC_SAFETY_STOP=enforce python training/scripts/inspect_standing_tray.py \
  eval/standing_tray_repros/evidence/u06_m16_standing_in_tray__s0 \
  --engine /path/to/contestant-pack/engine \
  --steps 484 --replay-step 484 --out /tmp/m16-s0-contact

MUJOCO_GL=cgl RC_SAFETY_STOP=enforce python training/scripts/inspect_standing_tray.py \
  eval/standing_tray_repros/evidence/u07_m24_standing_in_tray__s1 \
  --engine /path/to/contestant-pack/engine \
  --steps 731 --replay-step 731 --out /tmp/m24-s1-contact
```

Use the full recorder output for `--replay-range START:STOP`; compact bundles contain only selected steps. Inspection renders wrist/right/side views and writes contact coordinates, body/geom names, penetration, force vectors and original-meter samples. It asserts replayed joints within 1e-10 rad, part positions within 1e-8 m and mean TCP force within 1e-6 N of the original journal.

Validation: all seven stop steps and the M30 peak replayed successfully from the committed compact bundles; full journals also reproduced the contact-onset windows. Restoring all nine final states reproduced the recorded goal predicates (`geometry-checks.json`). Three focused tests check force-vector cancellation, contact-vector summation and that inspection leaves integration state unchanged:

```sh
python -m pytest -q tests/test_standing_tray_repro.py
```

`contacts.json` contains the onset steps/substeps, contact pairs, force curves and stop/peak contact details. `results.json` contains scores, limits and final poses. `geometry-checks.json` resolves gripper geom IDs to bodies/meshes and records bolt-head clearance. The new files are diagnostic tooling and evidence only.
