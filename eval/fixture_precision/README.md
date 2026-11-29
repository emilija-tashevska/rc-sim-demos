| Task / profile | Seeds | Success before → after | Mean points before → after | Stops before → after |
|---|---:|---:|---:|---:|
| `bolt_and_nut_to_fixture` / eval | 0–15 | 13/16 → 14/16 | 63.67 → 68.77 | 1 → 0 |
| `bolt_to_tray` / eval | 0–7 | 7/8 → 7/8 | 92.07 → 92.07 | 0 → 0 |
| `bolt_to_tray` / public | 0–7 | 8/8 → 8/8 | 103.87 → 103.87 | 0 → 0 |
| `h04_nut_m24_to_pocket` / eval | 0–7 | 8/8 → 8/8 | 88.37 → 88.37 | 0 → 0 |
| `h05_nut_m30_to_pocket` / eval | 0–7 | 8/8 → 8/8 | 93.86 → 97.33 | 0 → 0 |
| `h06_nut_m36_to_pocket` / eval | 0–7 | 8/8 → 8/8 | 94.55 → 94.55 | 0 → 0 |
| `h07_bolt_then_nut` / eval | 0–7 | 7/8 → 7/8 | 71.46 → 71.89 | 0 → 0 |
| `h08_nut_then_bolt` / eval | 0–7 | 8/8 → 8/8 | 73.95 → 74.44 | 0 → 0 |
| `h12_smaller_nut_to_pocket` / eval | 0–7 | 8/8 → 8/8 | 87.42 → 87.42 | 0 → 0 |


Baseline: `dt/main` **5f1bb30497105cfdff631193563202d3453dd9d5**. Evaluated policy: **a6dd821f6ff0a43091a4f48ebc10337f9c946ddd**. Later commits on this branch add evidence only. Means include failed episodes.

All 80 episodes per version used `RC_SAFETY_STOP=enforce`, native CGL, the contestant-pack engine, and the unchanged `scripted_eval.run_episode` loop. The `eval` runs use this repository's hidden-style profile, not the private judging profile. The additional public-profile tray sweep removes ambiguity about that regression gate. Room counts and dependency/source hashes are in [provenance.json](provenance.json). The VLM planner used its normal CPU fallback because local weights/GPU were unavailable.

Every previously successful seed still succeeds, no task mean decreases, and no protective stop is introduced. This is **not** a guarantee of unchanged per-seed scores: h05 seed 7 falls **96.85 → 90.21** points (nut XY **1.253 → 1.804 mm**); fixture seeds 14 and 15 fall by **0.05** and **0.40** points. These are included in the means and [comparison.json](comparison.json).

## Nut precision diagnosis and change

The dominant error is translation, not flat alignment. Across the 15 fixture seeds where the nut was placed (all except seed 12), median final XY error falls **1.387 → 0.326 mm**, maximum **2.372 → 1.165 mm**. Median yaw error modulo 60° stays **0.86°**, maximum **2.19°**. Seed 12 never places the nut; its 261.820 mm final error is shown rather than hidden in the per-seed table.

The previous close-up model fits only the mouth and chamfer throat. In the angled camera view, a strong dark edge belongs to the pocket floor. Treating that edge as the shallower throat creates height-parallax error. The old 2 mm minimum correction gate also discards useful smaller corrections. Pickup measurements were much closer to the part centre; the held nut has a consistent approximately **+0.7 mm gripper-local y** offset.

`pocket_edges.py` fits mouth, throat and floor edges at their actual heights. It tests whether rays to lower edges pass through the upper openings, so hidden wall edges cannot pull the fit. Pixel centres use the calibrated half-pixel convention. Visible neighbouring openings provide an independent rigid-fixture check when their result agrees within 1.5 mm. The fit keeps the existing flat-normal yaw, requires enough visible edges, and rejects corrections of 8 mm or more or costs of 2.5 px or more. The old fitter remains the fallback.

`skill_pocket.py` uses this fit for `hex_m30`, accepts useful sub-2 mm corrections for a held M30 nut, and subtracts the measured 0.7 mm grip offset in the **rotated gripper frame**. Insertion depth, release height, settling time, yaw selection and motion limits are unchanged. Residual error remains from image fitting and contact/settling; h05 seed 7 is the largest tradeoff in the requested regression set.

Twelve of the fourteen successful final fixture episodes are now limited by **bolt position** during the success hold; seed 14 remains limited by nut position and seed 10 has full quality. The score uses the worst measurement during the success hold, so final nut XY alone does not predict the entire score.

## Leaning-bolt diagnosis and change

Natural eval seeds **1, 3, 6, 8 and 15** enter the leaning lay-down path. No artificial scene was needed. Seed 1 starts with the bolt detected **26 mm** from the fixture. Baseline lays it down, loses it, then the stale-goal fallback reaches a **317.4 N protective stop at step 974**. Final seed 1 completes at **79.21 points**, without a stop; all five leaning seeds complete, and their first post-lay grasps confirm an M16 head.

There are three connected issues:

1. A leaning grasp can close on the head instead of the assumed upper shank. The predicted landing point can therefore be wrong by several centimetres. Moving the first leaning lay-down candidate from 6 cm to 12 cm away from the fixture and requiring 6 cm predicted end clearance gives the next grasp room. A controlled recovery-only experiment confirmed why clearance matters: the **left coupler**, not the fingertips, hit `fixture_box_113` near its 115 mm top face during a regrasp. See [clearance-contact.json](clearance-contact.json).
2. A 23 mm fragment cannot represent a complete approximately 60 mm M16 bolt. Post-lay detections must meet size-specific length and width bounds. Ambiguous or partial silhouettes aim another view instead of queuing a grasp. Up to three top-down views use the existing safe path checks: lift, turn above the fixture, translate, then approach. The detector also retries contrast and projection-height settings. Known stationary parts and nuts remain excluded.
3. The initial post-lay camera can remain tilted. Projecting head and tip onto the same low plane can misplace the head by centimetres. `laid_endpoints` reprojects the head and tip at their respective known heights before selecting the head grasp; the correction is applied only once. Head direction still comes from the lay-down orientation.

`motion.py`, `policy.py`, `planner.py`, `perception.py`, and safety thresholds are unchanged. New paths still go through the existing joint, speed and workspace checks.

## Per-seed fixture results

XY is Euclidean base-frame centre error against the pocket; yaw is the absolute flat-normal difference modulo 60°, both measured from simulator state after the episode. Ground truth is collected only by the evaluation harness and never supplied to the policy.

| Seed | Room | Success before → after | Points before → after | Nut XY error mm before → after | Nut yaw error ° before → after | Protective stop before → after |
|---:|---|---|---:|---:|---:|---|
| 0 | office | pass → pass | 79.61 → 79.62 | 1.217 → 0.286 | 0.64 → 0.72 | none → none |
| 1 | real_cell | fail → pass | 7.50 → 79.21 | 1.926 → 0.493 | 0.16 → 0.16 | 317.4 N @ 974 → none |
| 2 | industrial_bay | pass → pass | 75.82 → 75.82 | 1.992 → 0.402 | 0.91 → 0.91 | none → none |
| 3 | workshop | pass → pass | 78.23 → 78.64 | 1.007 → 0.253 | 1.62 → 1.62 | none → none |
| 4 | real_cell | pass → pass | 77.83 → 77.83 | 0.659 → 0.150 | 0.69 → 0.69 | none → none |
| 5 | industrial_bay | pass → pass | 76.98 → 76.98 | 1.526 → 0.321 | 0.60 → 0.60 | none → none |
| 6 | office | pass → pass | 73.58 → 76.99 | 1.404 → 0.326 | 0.78 → 0.78 | none → none |
| 7 | workshop | pass → pass | 74.97 → 78.45 | 2.318 → 1.021 | 0.96 → 0.96 | none → none |
| 8 | workshop | pass → pass | 73.71 → 74.70 | 2.372 → 0.484 | 0.77 → 0.77 | none → none |
| 9 | real_cell | pass → pass | 78.05 → 80.21 | 1.387 → 0.165 | 0.92 → 0.92 | none → none |
| 10 | industrial_bay | pass → pass | 79.26 → 79.26 | 0.550 → 0.494 | 0.86 → 0.86 | none → none |
| 11 | workshop | pass → pass | 78.13 → 78.13 | 1.371 → 0.224 | 2.19 → 2.19 | none → none |
| 12 | office | fail → fail | 0.00 → 0.00 | 261.820 → 261.820 | 24.94 → 24.94 | none → none |
| 13 | industrial_bay | fail → fail | 7.50 → 7.50 | 1.292 → 0.304 | 1.48 → 1.48 | none → none |
| 14 | real_cell | pass → pass | 79.46 → 79.41 | 1.152 → 1.165 | 0.84 → 0.84 | none → none |
| 15 | real_cell | pass → pass | 78.04 → 77.64 | 1.705 → 0.751 | 1.86 → 1.86 | none → none |


Remaining failures are unchanged in type:

- **Seed 12:** the initial planner repeatedly targets an unrelated 23 mm fragment about 250 mm from the fixture. It never enters the lay-down path and runs out of time with neither goal completed.
- **Seed 13:** the planner only schedules the nut. Subsequent wide views still produce no bolt goal; the episode runs out of time at 7.5 points. The nut itself improves from 1.292 to 0.304 mm error.
- Regression failures remain tray/eval seed 0 and h07 seed 1. Neither adds a protective stop.

Selected before/after policy logs are in [logs/](logs/). Full per-episode scores, nut errors, safety peaks and final quality limiters are in [before.json](before.json) and [after.json](after.json). [comparison.json](comparison.json) includes every requested seed, including the individual score losses.

## Reproduction

Use a Python environment containing MuJoCo 4.0.1, OpenCV, NumPy, SciPy and Pillow. `ENGINE` points to the contestant-pack engine directory, containing `rc_engine/`. Supply separate policy snapshots for `BEFORE` (5f1bb30) and `AFTER` (a6dd821); the harness comes from this branch. Each `--out` directory must be new.

```bash
export RC_SAFETY_STOP=enforce MUJOCO_GL=cgl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
ENGINE='/path/to/contestant-pack/engine'
BEFORE='/path/to/baseline-5f1bb30'
AFTER='/path/to/candidate-a6dd821'

for VERSION in before after; do
  if [ "$VERSION" = before ]; then POLICY="$BEFORE"; else POLICY="$AFTER"; fi
  python training/scripts/fixture_precision_eval.py --repo "$POLICY" \
    --engine-dir "$ENGINE" --tasks bolt_and_nut_to_fixture --profile eval \
    --seeds 0-15 --workers 3 --detail --out "runs/fixture-$VERSION"
  python training/scripts/fixture_precision_eval.py --repo "$POLICY" \
    --engine-dir "$ENGINE" --tasks 'bolt_to_tray,h04*,h05*,h06*,h07*,h08*,h12*' \
    --profile eval --seeds 0-7 --workers 2 --out "runs/regression-$VERSION"
  python training/scripts/fixture_precision_eval.py --repo "$POLICY" \
    --engine-dir "$ENGINE" --tasks bolt_to_tray --profile public \
    --seeds 0-7 --workers 2 --out "runs/public-tray-$VERSION"
done
```

The harness delegates execution to `training/scripts/scripted_eval.py`, asserts enforced protective stops, enforces the 90 s cumulative act budget, and adds final nut measurements. `--detail` saves per-step part positions and skill-camera frames for diagnosis. The saved detail stream is not a full MuJoCo state replay.

## Tests

`PYTHONPATH=rc_sdk:. python -m pytest -q tests`: **199 passed, 1 skipped, 2 failed**. Both failures are the existing parameterizations of `test_goal_pixels_cannot_promote_larger_decoy_when_smaller_bolt_is_unconfirmed`; they reproduce on 5f1bb30. No planner change is included. The 27 focused hole/precision tests pass, including saved rendered pocket-centre checks, refusal to grasp a 23 mm fragment, known-size bounds, height-parallax round trips and acceptance of a valid 0.5 mm pocket correction. All 160 baseline/final simulation episodes completed without Python errors or act-budget overruns.
