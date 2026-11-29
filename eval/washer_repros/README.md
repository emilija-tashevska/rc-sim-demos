| Pack / seed | Room | Required parts / bore | Result | Steps | Points | Exact failure point |
|---|---|---|---|---:|---:|---|
| h16 / 0 | office | M33 washer / M30 | PASS | 230 | 85.03 | — |
| h16 / 1 | real_cell | M33 washer / M24 | PASS | 222 | 82.62 | — |
| h16 / 2 | industrial_bay | M33 washer / M16 | FAIL | 1200 | 4.22 | Release impact at 216; XY error exceeds tolerance at 217 |
| h16 / 3 | workshop | M20 washer / M16 | FAIL | 1200 | 1.42 | Washer slips from the closed grasp during transport at 165 |
| h17 / 0 | office | M33 washer + M30 bolt / M30 | PASS | 912 | 73.49 | — |
| h17 / 1 | real_cell | M33 washer + M24 bolt / M24 | FAIL | 1200 | 2.12 | At 21, plan omits the hidden washer and starts the dependent bolt goal |
| h17 / 2 | industrial_bay | M33 washer + M30 bolt / M30 | FAIL | 1200 | 2.08 | At 21, plan omits the mostly hidden washer and starts the dependent bolt goal |
| h17 / 3 | workshop | M33 washer + M24 bolt / M24 | PASS | 1062 | 75.86 | — |

# Washer suite failures on integrate6

Both packs pass **2/4**, with mean scores **43.32** (h16) and **38.39** (h17). No episode has a protective stop, decoy violation that zeroes its score, exception or cumulative act-budget overrun. The largest step-averaged TCP force across all eight is 62.10 N, below the 150 N limit.

These are exact local suite seeds, using the unchanged `emilija/integrate6` source at `5076e84c22da164b18a4d632d74fa85864bf4b5a`, its original `eval/hidden_suite/h16_washer_over_bore.json`, `h17_bolt_through_washer.json`, and `profiles/eval.json`. The branch resolved to the same commit as judged run 179 when fetched. There are no manually reconstructed poses or substitute rooms here. Original input copies and SHA-256 hashes are included. Runtime is MuJoCo 4.0.1, native CGL, three-camera JPEG-90 observations, `RC_SAFETY_STOP=enforce`, single-threaded numerical libraries. Local execution has no VLM GPU/weights; these are the unchanged policy's CPU fallback results, not a claim about GPU/VLM equivalence.

## h16 seed 2: accurate approach, sideways displacement on release

The policy identifies and grasps the correct M33 washer. Its bore close-up refines the target from approximately `(0.6255, −0.0293)` to `(0.6267, −0.0257)` m. Immediately before opening, at step 214, the washer's XY error is only **0.726 mm**. The dominant failure is not an incorrect bore estimate.

The held washer is tilted **5.60°** and its centre is **7.06 mm above the seated centre height**. Opening starts at step 215. At step 216, physics substep 6 (zero-based), its low rim contacts fixture boxes/pieces. The recorded fixture impulse on the washer over that control step is approximately `(-0.000418, -0.000874, +0.003614)` N·s. It is pushed toward negative Y while falling and levelling. There is no gripper contribution to TCP force at steps 216–217.

| Step | Gripper command | Washer XY error | Height error | Tilt |
|---|---:|---:|---:|---:|
| 214 | closed | 0.726 mm | 7.062 mm | 5.603° |
| 215 | open | 0.746 mm | 7.212 mm | 5.604° |
| 216 | open | 3.227 mm | 2.593 mm | 4.517° |
| **217** | open | **6.986 mm** | 1.250 mm | 2.332° |
| 220 | open | 7.292 mm | 0.0015 mm | 0.0025° |

It finally rests **7.293 mm off-centre**, against a **5 mm** XY tolerance, with acceptable height and tilt. Saved-state/action replay reproduces this trajectory. The evidence establishes a tilted release and fixture-impact displacement; it does not establish which grasp or release modification alone would fix it.

![The washer after release: on the fixture but displaced from the bore centre](h16-s2-after-release.png)

Recovery then searches for the washer at its old table coordinate rather than its new fixture location. Step 256 reports no placeable part and launches that stale fallback. Both grasps are empty; by step 484 it has exhausted recovery and waits to step 1200.

## h16 seed 3: the thin washer slips during transport

The close-up correctly changes the initial M33 guess to **M20** (36.3 mm measured outer diameter). The grasp initially works: at step 137 the washer is held above the table, and the policy reads gripper 0.27 before queuing the complete place path.

During the horizontal transfer its tilt grows from **6.99° at 155** to **10.30° at 163**, then **11.10° at 164**. At **165**, the supporting pad contacts collapse: the first two physics substeps retain only weak contacts, then no washer contact above the recorder's 0.01 N reporting threshold remains. The engine marks the washer released. The command remains **closed** throughout this transition. There is no fixture or table collision at the loss of grip. The thin rim grasp has become unstable; the washer drops during transport rather than being deliberately released at the destination.

By step 170 the washer is back near the table. It settles at `(0.53102, −0.30173)` m, **273.58 mm from the bore**, **115.00 mm below the required height**. The queued motion continues to the destination with an empty gripper. No second hold check interrupts the transfer; the skill subsequently counts the placement and recovery again tries the old table coordinate. This explains why a "holding M20" log does not prove successful delivery.

## h17 seeds 1–2: hidden prerequisite omitted, bolt inserted into a bare bore

Both instructions require the washer first and the bolt through it. At the first survey, step **21**, both plans contain only `bolt ... -> bore ... on washer`. The bolt skill runs even though the washer has neither a planned nor a completed placement.

Saved-state segmentation and frozen-policy perception explain the omission:

- **Seed 1:** zero washer pixels are visible. Its projected centre `(447.2, 237.0)` lies behind `gripper/left_pad`. All detections belong to the bolt or clutter.
- **Seed 2:** only 73 washer pixels are visible, of which 61 are excluded by the policy's robot mask. The remaining 12 are below the 25-pixel component threshold even before other filtering. There is no washer detection. Its centre `(466.2, 245.5)` is also behind the left pad.

![The washer centre projects behind the left finger in h17 seed 1](h17-s1-occluded-washer.png)

The wider-view trigger in `perception_wide.unexplained` compares visible moving detections with changed **seats**. A washer and a bolt share one bore, so a visible moving bolt can account for that single changed seat while the instruction's washer prerequisite remains unexplained. Neither failure takes the initial wider views. In contrast, passing h17 seeds 0 and 3 do take those views and plan the washer first. That comparison supports the missing-view diagnosis; it is not an intervention test of a proposed fix.

The dependency annotation `on: washer` does not prevent dispatch to the bolt skill. Seed 1 releases the bolt over the bare bore by step **473**; seed 2 recovers from initial leaning-bolt grasp errors and does so by **593**. Independent final-state measurement shows that both bolts fit the *bare-bore* goal:

| Failed case | Bare-bore bolt XY / height / tilt | Required washer XY / height error |
|---|---|---|
| h17 seed 1 | 0.147 mm / 0.056 mm / 0.093° | 401.27 mm / 115.00 mm |
| h17 seed 2 | 1.750 mm / 0.013 mm / 0.047° | 334.91 mm / 115.00 mm |

They fail the actual stacked goal because the washer remains on the table. The engine's stacked-bolt height errors of **108.73 / 109.99 mm** are measured relative to the missing washer's actual top surface on the table; they do **not** mean the bolt is hovering that far above the fixture. Seed 1 retries the bolt's stale table coordinate. Seed 2's review declares the bore filled at 595 and stops useful work even though the washer prerequisite is absent. Both finish at 1200 with about two progress points.

## Why some passing scores remain low

Finish quality is the minimum across every measurement and all **six success-hold samples**. Final geometry alone can hide the limiting settling transient. These quality values were independently recomputed from the journal and match the engine's returned scores:

| Passing case | Quality | Limiting hold sample |
|---|---:|---|
| h16 seed 0 | 52.14% | Washer XY 3.045 mm at 226, tolerance 5 mm |
| h16 seed 1 | 43.02% | Washer height 1.355 mm at 217, tolerance 2 mm; it settles lower afterward |
| h17 seed 0 | 38.94% | Bolt XY 2.124 mm at 907, tolerance 3 mm |
| h17 seed 3 | 86.62% | Washer XY 1.752 mm at 1057, tolerance 5 mm |

The first priorities suggested by this evidence are: enforce the washer prerequisite before bolt insertion; trigger another view when a named required part is missing even if its seat is already accounted for; stabilize the thin-washer grip and release; and recover from the moved part's current location. No policy changes were made or tested here.

## Reproduce and inspect

The recorder takes both policy source and suite inputs from the same frozen commit. That commit must exist in the local repository (or use `--repo` to select the team checkout). The original packs/profile are copied under `inputs/` for audit; the command below uses the committed originals.

```sh
for task in h16_washer_over_bore h17_bolt_through_washer; do
  for seed in 0 1 2 3; do
    MUJOCO_GL=cgl RC_SAFETY_STOP=enforce OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 python training/scripts/replay_safety_episode.py \
      --engine '/path/to/contestant-pack/engine' --suite --task "$task" --seed "$seed" \
      --revisions 5076e84c22da164b18a4d632d74fa85864bf4b5a --control-only \
      --out "/tmp/washer-repros/${task}-s${seed}"
  done
done

MUJOCO_GL=cgl RC_SAFETY_STOP=enforce python training/scripts/inspect_safety_episode.py \
  /tmp/washer-repros/h16_washer_over_bore-s2/5076e84c22 --steps 214,217,220 \
  --replay-range 214:220 --out /tmp/washer-release

MUJOCO_GL=cgl RC_SAFETY_STOP=enforce python training/scripts/inspect_safety_episode.py \
  /tmp/washer-repros/h16_washer_over_bore-s3/5076e84c22 --steps 160,164,171 \
  --replay-range 160:165 --out /tmp/washer-drop

MUJOCO_GL=cgl RC_SAFETY_STOP=enforce python training/scripts/inspect_safety_episode.py \
  /tmp/washer-repros/h17_bolt_through_washer-s1/5076e84c22 --steps 21 --detect \
  --out /tmp/washer-occlusion
```

Use EGL on Linux and fresh output directories. Replays independently restore each preceding integration state and apply its recorded action; joint positions match within 1e-10 rad and part positions within 1e-8 m. All eight final states were restored and their goal measurements verified. The three force-accounting tests pass. Cumulative policy-act time was 9.77–15.23 s per episode, below the enforced 60 s budget.

`results.json` includes outcomes, final measurements, fingerprints and success-hold limits; `failure-states.json` contains the decisive poses; `contact-replays.json` contains per-substep washer contact aggregates; `h17-s*-visibility.json` contains perception and segmentation evidence. Full integration-state journals and actions are regenerated by the commands above. The related [tray/run-179 investigation](../tray_seed0_repro/README.md) uses the same recorder. Only new files are added relative to `dt/main`.
