| Fixture repetition | Judged result / steps / score | Local reconstruction / steps / score | Diagnosis |
|---|---|---|---|
| 1 | PASS / 728 / 79.63 | **PASS / 726 / 80.32** | Both parts seated |
| 2 | PASS / 895 / 77.24 | **PASS / 896 / 75.73** | Standing nut is knocked flat, then seated |
| 3 | FAIL / 1200 / 7.50 | **FAIL / 1200 / 7.50** | Bolt identity lost after lay-down; recovery exhausts the episode |
| 4 | PASS / 906 / 79.05 | **PASS / 906 / 76.39** | Standing nut is knocked flat and identified as M30 |

# Run 179 fixture reconstructions

[Run 179](https://www.aiengine.exchange/sessions/045d4495-f69a-4c4a-bd6c-91b3394e84c3/policy/179) scored while the tray-seed investigation was running. Its overall score is 54.42; public fixture score is 60.86. These tests use its exact submitted source, `5076e84c22da164b18a4d632d74fa85864bf4b5a`, unchanged. The reported model revision is `bf7484353490a134b9880838c606f4a98070e3ea` in `digital-twins-rc/scripted`; runtime v13/rules 8.

These are reproducible **reconstructions from logged estimates**, not exact judged-state replays. The original seed, room, lighting, clutter and full part orientations are unavailable. Recipes use visual seed 0/workshop, omit unobserved clutter and state orientation assumptions explicitly. The leaning pose is fitted to the engine's legal fixture-contact geometry. The local VLM is unavailable without GPU/model weights; the judged logs explicitly selected the rule plan in all four initial plans. Later recovery is not identical between local and judged runs.

## Repetition 3: exact local failure sequence

1. **Step 131:** the initial leaning-bolt grasp succeeds (policy gripper reading 0.148). Recorded physics shows the bolt rising from Z = 32 mm to approximately 246 mm, then being lowered and released onto the table. This is not an initial missed grasp.
2. **Step 237:** after lay-down, the bolt is at `(0.772611, −0.108730)` m. MuJoCo segmentation reports **zero visible small-bolt pixels** in the wrist image. The policy nevertheless announces a bolt at `(0.805632, −0.220323)` m, **116.4 mm from the actual bolt**. The selected detection's image centre belongs to `part_nut`; its estimated length is 58.27 mm, width 53.69 mm, and hole fraction zero. `_laylook` accepts it because its hole/length/distance gates admit the nut silhouette; it does not establish bolt identity.
3. **Step 300:** the attempted grasp closes on nothing (policy gripper reading 0.073).
4. **Step 394:** the survey now contains 251 rendered small-bolt pixels. The detector returns a fragment centred on `part_small_bolt`, but measures its length as **23.07 mm**. `_resurvey` requires length >35 mm and rejects it. The bolt is physically present; it has become unusable to this recovery path.
5. **Steps 501–703:** the nut is correctly found and inserted. Engine truth confirms the nut remains seated from the recorded step 703 through the final state.
6. **Step 805:** visual review reports both seats empty despite that seated nut. The planner sees no remaining placeable part. Fallback retries the nut's stale table coordinate `(0.786, −0.202)` at steps 805 and 896; both grasps are empty. These retries consume the recovery time without addressing the bolt.
7. **Step 1120:** this reconstruction finally plans the small bolt again, at `(0.749, −0.122)`. Only 80 control steps remain. The episode ends at **1200** with the nut seated and the bolt still on the table, 215.44 mm from the bore, 98.98 mm wrong in height and 85.44° wrong in tilt. There is no protective stop or policy time-budget overrun.

![Post-lay-down wrist view: the chosen detection is the nut, while the small bolt is not visible](rep3-step237-wrist.png)

`rep3-visibility.json` contains JPEG-90 perception outputs, segmentation counts and the body under each detection's centroid. A centroid label is evidence about that pixel, not a perfect object-mask association. The selected step-237 centroid is the nut, and the true bolt has no rendered pixels anywhere in the frame. `rep3-selected-states.json` supplies the corresponding physical part poses and goal errors; `rep3.policy.txt` supplies the full local policy log.

The judged repetition has the same early sequence: leaning grasp, lay-down, claimed bolt near `(0.810, −0.215)`, empty grasp, failed reacquisition, then nut insertion. Its later recovery differs: it attempts a twin plan that the policy safety layer refuses, then reviews both seats as empty and retries the old nut location. Those policy-level refusals are not engine protective stops. The final late bolt plan above occurs locally and is not claimed as a judged event.

The primary remaining issue is identity and visibility after lay-down. The recovery needs a view that contains the actual moved bolt and a check that the selected detection is a bolt; simply widening the spatial search could admit more nuts/decoys. The 35 mm fragment filter and the false-negative seat review are additional recovery problems. This PR makes no policy changes.

## Passing repetitions and precision

Repetition 2 knocks the edge-standing nut down at local step 627, remeasures its flats at 757 and seats it by 896. Repetition 4 does the same at steps 650 and 776, finishing at 906. The formerly failing edge-standing cases therefore pass with this submitted source. Repetition 4's initial plan still labels the nut M24, but its destination remains `hex_m30`; the close-up handling recognizes M30 before insertion.

| Local final placement error | Rep 1 | Rep 2 | Rep 4 |
|---|---:|---:|---:|
| Bolt XY / height (mm) | 1.104 / 0.047 | 1.601 / 0.089 | 1.181 / 0.048 |
| Nut XY / height (mm) | 0.946 / 0.027 | 0.276 / 0.027 | 1.462 / 0.027 |
| Nut flat alignment (degrees) | 0.100 | 1.492 | 0.075 |

The judged precision reports were 78.9% (rep 1, nut height limiting), 78.4% (rep 2, nut position limiting), and 100% (rep 4). The local residuals are **not** measurements of the judged final poses: the reconstructed initial conditions and rendering differ. Precision loss cannot be attributed to a single millimetre offset from these approximate scenes. Local step-averaged peak TCP forces were 0.854, 20.676, 36.426 and 6.638 N for repetitions 1–4; every episode ran with `RC_SAFETY_STOP=enforce`.

## Reproduce

The `rep*.json` files are input recipes for the new harness, not task packs to upload to the judge. They record fixture pose, part estimates, assumptions and judged results. Use the contestant engine and MuJoCo 4.0.1; the source fingerprint is in `results.json` and matches the [tray-seed experiment](../tray_seed0_repro/README.md).

```sh
for rep in 1 2 3 4; do
  MUJOCO_GL=cgl RC_SAFETY_STOP=enforce OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 python training/scripts/replay_safety_episode.py \
    --engine '/path/to/contestant-pack/engine' \
    --scene "eval/run179_repros/rep${rep}.json" \
    --revisions 5076e84c22da164b18a4d632d74fa85864bf4b5a \
    --control-only --out "/tmp/run179-rep${rep}"
done

MUJOCO_GL=cgl RC_SAFETY_STOP=enforce python training/scripts/inspect_safety_episode.py \
  /tmp/run179-rep3/5076e84c22 --steps 237,394,1120 --detect --local-steps 237 \
  --out /tmp/run179-rep3-visibility
```

Use EGL on Linux. The submitted commit must already exist locally, or supply its repository via `--repo`. All four local episodes stayed within the 60 s cumulative act budget (12.36–14.06 s measured). Full saved-state journals and actions are generated locally; compact results, final goal measurements and policy logs are retained here. No policy code, existing files or scoring rules were modified.
