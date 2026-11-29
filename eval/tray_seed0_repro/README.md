| Unchanged policy revision | Public `bolt_to_tray`, seed 0 | End step | Score | Peak control-step TCP force |
|---|---|---:|---:|---:|
| `90ad82ba69` — run 158 source | FAIL: force stop | 70 | 0.00 | 186.675 N |
| `2f51e4f62` — retry-bookkeeping fix | FAIL: force stop | 54 | 0.00 | 335.709 N |
| `939aa86023` — team main when testing began | **PASS** | 144 | **105.59** | **19.049 N** |
| `5076e84c22` — run 179 source | FAIL: force stop | 155 | 0.00 | 335.709 N |

# Public seed-0 tray diagnosis

The open right finger pad collides with the cyan fixture during the low grasp approach. The stop happens before the gripper closes around the leaning bolt. This is a fixture-clearance failure, not excessive squeezing of the bolt.

The step-70 failure is reproduced on run 158's source. Its measured force is **186.675 N averaged over the control step**, peaking at **236.849 N within the step**. The reported approximately 800 N amplitude was **not** reproduced. The environment stops above 150 N. The same exact initial physics state was used for all four revisions; later policies take different numbers of survey/approach steps.

## Evidence

`step70-contact-replay.json` was obtained by restoring step 69 with `mj_setState(mjSTATE_INTEGRATION)` and applying the original recorded action. The resulting joints matched the recorded step 70 within 1e-10 rad and the mean force within 1e-6 N.

- Steps 64–69: zero measured TCP force.
- Step 70's ten 5 ms substeps: 128.04, 127.71, 122.41, 145.49, 192.09, 219.16, 228.30, 232.12, 234.57, 236.85 N.
- Every TCP-force contribution comes from `gripper/right_pad1` contacting `fixture_box_111` or `fixture_box_113`. There is no bolt contribution to the stop force.
- The commanded gripper value is 1.0 (open). The bolt body's displacement from reset to stop is only 0.0185 mm.
- The force is the norm of the **vector sum** of contact forces, averaged over the ten physics substeps. Adding individual contact magnitudes would misreport the safety meter.

![The right finger contacts the fixture during the open approach](step70-side.png)

The exact seed produces the `office` room, no active clutter, fixture position `(0.559183, 0.018756)` m and yaw −76.666°. The bolt starts leaning against it; see `initial.json` for its complete pose. Z coordinates in simulator snapshots are world coordinates; policy grasp heights below are robot-base coordinates.

## Why one tested revision passes

Existing commit `ec9c00189f786977e28558a688bbe3f3a3b6610d` adds a height-aware tray grasp for a long, fixture-adjacent, partially segmented bolt. It is present in tested `939aa860231cff32503157aa3d6ce2430f72beeb`, but absent from run 179's submitted `5076e84c22da164b18a4d632d74fa85864bf4b5a`.

The old approach treats the detected footprint as a lying bolt: it uses a table-plane position/orientation and descends to gripperframe Z = −47.3 mm. In the passing revision, the same initial scene activates `leaning_pick`. Reprojecting the head, tip and centre at different heights moves the grasp centre by 22.6 mm, changes the axis from about 161.0° to 129.3°, and uses Z = −10 mm. That revised approach clears the fixture, then lifts before transporting the bolt to the tray. These changes act together; this comparison does not isolate which one is sufficient alone.

Therefore seed 0 does **not** fail on every tested version. Ensure a future submission actually contains the height-aware grasp change; an already-scored run can use a different source history from the latest team checkout. Run 179's four successful judged tray repetitions are different seeded scenes and do not establish that this practice seed passes.

No policy code was changed for these experiments.

## Reproduce

Use the render-capable contestant engine and an environment with MuJoCo 4.0.1, NumPy, OpenCV and Pillow plus the policy's dependencies. The tested engine Python-source SHA-256 is `e38a1531ba8cc9011122d2c5a7a4a6f782a8cc70541c09d467e38ff7a155af8e`. The recorder writes that fingerprint with every run. Required commit objects must exist in the repository given by `--repo`; no moving branch is used in this command.

```sh
MUJOCO_GL=cgl RC_SAFETY_STOP=enforce OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 python training/scripts/replay_safety_episode.py \
  --engine '/path/to/contestant-pack/engine' \
  --task bolt_to_tray --seed 0 \
  --revisions 90ad82ba69499b84fbef1023535a6e3434d93115 \
    2f51e4f6287592d864ed6ccd1150ed4f7c81c6d3 \
    939aa860231cff32503157aa3d6ce2430f72beeb \
    5076e84c22da164b18a4d632d74fa85864bf4b5a \
  --out /tmp/tray-seed0

MUJOCO_GL=cgl RC_SAFETY_STOP=enforce python training/scripts/inspect_safety_episode.py \
  /tmp/tray-seed0/90ad82ba69 --steps 69,70 --replay-step 70 --out /tmp/tray-contact
```

Use `MUJOCO_GL=egl` on Linux. Output directories must not already exist. The built-in task/seed is used directly, with no pose overrides. The harness snapshots committed source with `git archive`, sends ordinary three-camera JPEG-90 observations, preserves action chunks, and enforces a 60 s cumulative policy-act budget. All four local episodes used less than 11 s. Local execution is CPU-only; the optional VLM was unavailable in revisions that support it. This is not a GPU/VLM equivalence claim.

Full integration-state journals, actions and substep contacts are written to the output directory; this PR retains compact results, policy logs and the decisive contact evidence. `inspect_safety_episode.py` also renders selected saved states and can repeat the frozen policy's perception with `--detect`.

Validation: three contact-accounting tests cover cancellation, vector summation and unchanged physics state. Four complete safety-enforced episodes and the exact step-70 replay were run. The subsequent judged fixture run is covered in [run 179 reproductions](../run179_repros/README.md).
