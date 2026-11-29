# Close-up seat refinement

`policy/scripted/seat_refine.py` measures a named empty bore or hex pocket from a
640×360 RGB wrist image. It uses calibrated FK and the fixture dimensions already
in `geometry.json`; no training, weights, simulator access or policy state is needed.

```python
from .seat_refine import refine_seat

seat = refine_seat(rgb, joint_pos, "hex_m24", fixture_pose)
if seat is not None:
    x, y, flat_normal_yaw = seat
    # Use this seat's measured centre for the insertion target.
```

`fixture_pose` is the existing `(fixture_x, fixture_y, fixture_yaw)` tuple from
`perception.fit_fixture`, in robot **base_link**, metres and radians. The return
value is the **seat centre**, not a replacement fixture origin. Pocket yaw is the
outward normal of a flat (same convention as `skill_pocket.seat_pose`), modulo
60°, with its representative chosen near the prior. A round bore has no
observable yaw, so it returns the prior fixture yaw.

Call before the part covers the opening. The intended camera height is 150–250
mm above the top face. The named seat should be fully visible; placing it near
pixel `(320,100)` keeps it above the gripper in the wrist image. The API only
measures an image; it does not generate or execute a robot path. Integration
into the hole/pocket skills remains with their owners; this branch changes none
of the existing policy, skill, planner or perception files.

The prior selects the correct seat within a 12 mm correction neighbourhood.
Actual fixture position/yaw may vary over the full task range. Hex orientation
search covers ±8° around the prior. Input checks reject unknown/tray seats,
non-finite poses, wrong image shape/type, distant survey views, and grazing
views. Uncertain, obstructed, out-of-view or conflicting measurements return
`None`; the caller should retain its current target or obtain another clear view.
There is no claim that a returned estimate is always accurate to 0.5 mm in an
unseen scene; measure both error and rejection rate on the target conditions.

## Method

Gradient ridges are localized below pixel resolution and projected with
`geom.to_plane`. Raster samples are at pixel index + 0.5 relative to the
calibrated pinhole projection. The model fits the **outer mouth at top_z** and
the **throat at top_z minus chamfer**, each at its specified radius/across-flats.
This avoids treating the deeper cavity silhouette as a top-plane opening.
A local search initializes robust circle/hex fits; coverage around the perimeter
and cyan pixels outside the rim validate them. Independent boundaries must
agree, except that a strongly supported bore throat can rescue a weak outer
mouth. If direct fitting fails, independently measure at least two neighbouring
openings and register their known centres as a rigid fixture. Require a long
enough baseline, bounded extrapolation, agreement within 0.35 mm, and a visible
cyan recess at the inferred target. This recovers small bores whose chamfer is
poorly shaded. The solver never substitutes the prior as a successful measurement.

## Development render results

The [recorded 48-view smoke test](results/smoke.md) accepted **44/48** views:
24/24 bores and 20/24 pockets. Every accepted result was within 0.5 mm; median,
p95 and maximum XY error were **0.090 / 0.289 / 0.395 mm**. Four ambiguous pocket
views returned `None`. Hex yaw median/p95 error was 0.293°/0.556°. CPU p95 latency
was 178 ms on the development Mac, including the neighbouring-seat fallback.

These images were also used during development: this is a small smoke test,
not an independent held-out accuracy guarantee. It does not test a held part
covering the opening, insertion trajectories, or hidden lighting. The JSON
report contains every view and rejection; `input-sha256.json` identifies the
cached JPEGs and their manifest. Run fresh seeds for broader validation.

## Reproduce

Use the contestant-pack engine with rooms/assets, or build a render-capable copy:

```bash
python training/scripts/build_eval_engine.py --out /tmp/rc_eval_engine
MUJOCO_GL=egl python training/seat_refine/render.py \
  --engine /tmp/rc_eval_engine --out /tmp/seat-refine-data
python training/seat_refine/eval.py \
  --data /tmp/seat-refine-data --out /tmp/seat-refine-results
python -m pytest -q training/seat_refine/test_seat_refine.py
```

On macOS use `MUJOCO_GL=cgl`; rendering needs access to the WindowServer. The
renderer defaults to **48 images**: two independently randomized fixture poses
in each of four rooms, all six seats per pose. Every fixture is moved explicitly
by a uniform ±50 mm in each table axis and ±25° yaw from nominal. Camera heights
cycle through 150/200/250 mm. Images use JPEG quality 90. A 3 mm-per-axis Gaussian
translation / 1.5° yaw error supplies a realistic imperfect fixture prior.
Parts are moved away from the fixture, while the real arm and its shadows
remain. This measures empty-seat localization, not insertion success or
occupied-seat performance. Lighting comes from public profile resets; the
fixture pose range matches hidden eval, but this is not a full hidden-profile
or real-camera benchmark.

Use a fresh output directory. `--poses N --seed S` scales the test; `--check-poses`
validates IK, exact camera calibration and room availability without GL. The
manifest stores the true pose, independent prior, joints, seat and camera height.
The evaluator receives only RGB, joints, seat name and prior; truth is used only
for scoring. It reports accepted/total, median/p95/max XY error, **≤0.5 mm divided
by all views**, hex yaw error modulo 60°, and CPU latency, per room and seat type.
Annotated JPEGs use green for truth, orange for the prior and magenta for the
refinement. Do not report errors only on accepted images without the acceptance
and all-view success counts beside them.
