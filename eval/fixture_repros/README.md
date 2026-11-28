# Public fixture reconstructions

| Rep | Judged run 158 | Reconstruction on `2f51e4f` |
|---|---|---|
| 2 | 7.50; only the bolt planned; timeout at 1200 | Physics reset validated; rendered end-to-end run pending |
| 3 | 7.50; leaning bolt laid down, empty grasp, then lost; timeout at 1200 | Physics reset validated; rendered end-to-end run pending |
| 4 | 7.69; close-up classified the M30 nut as M24 and changed the pocket; timeout at 1200 | Physics reset validated; rendered end-to-end run pending |

These are **approximate, deterministic scene recipes**, not recovered judged simulator states.
The public logs expose perception estimates, not ground truth, and omit the seed,
initial quaternions, room, visual variation, exact instruction wording and clutter poses.
The three JSON files record the estimates, source links, selected surrogate poses and assumptions.
They require `fixture_repros.py`; they are not ordinary engine task packs: a normal pack cannot
fix an episode's fixture pose. The runner uses the unmodified public task's parts, goals, decoy
rules, success hold, 1200-step budget and score. It replaces only the episode layout and instruction.

Source: [run 142](https://www.aiengine.exchange/sessions/045d4495-f69a-4c4a-bd6c-91b3394e84c3/policy/142)
at `7201302`, and [run 158](https://www.aiengine.exchange/sessions/045d4495-f69a-4c4a-bd6c-91b3394e84c3/policy/158)
at `90ad82b`. Initial fixture estimates and survey detections match between runs.
Run 142 rep 3 attempted a direct grasp, whereas run 158 introduced lay-down recovery and lost the bolt.
Run 142 rep 4 repeatedly selected the large decoy for bore_m16; run 158 reached the nut and retargeted it.
Do not conflate these different downstream paths.

## Running

Use Python with MuJoCo 4.0.1, NumPy, SciPy, OpenCV, Pillow and the existing policy dependencies.
`--engine` is the contestant pack's render-capable engine directory. On macOS use `MUJOCO_GL=cgl`
outside the Codex sandbox (the sandbox cannot open a CoreGraphics connection); Linux uses `egl`.

```sh
RC_SAFETY_STOP=enforce MUJOCO_GL=cgl python training/scripts/fixture_repros.py \
  --policy-repo /path/to/latest/team/checkout \
  --revision 2f51e4f6287592d864ed6ccd1150ed4f7c81c6d3 \
  --engine /path/to/contestant-pack/engine --out /tmp/fixture-repros
```

Add `--validate` for reset-only physics checks, with no rendering or policy execution.
The output directory must be new. Default is three episodes in workshop, one process at a time.
Use `--rooms all` for all four room surrogates, or `--reps 3` to isolate the leaning bolt.
The chosen room is not claimed to match the judge. Visual seed 0 is a reproducibility choice,
not a recovered judged seed. Unobserved clutter is omitted rather than assigned invented positions.

The runner archives the requested Git commit into the output directory before execution,
so concurrent edits in the team checkout cannot change the tested policy. The default is the exact
integration commit containing the retry fix. No policy code is edited, patched or mocked.
Each subprocess loads a fresh policy and sees only the normal JPEG-quality-90 encoded observation.
Truth is recorded separately by the harness; it is never included in `policy.act` inputs.
The 90-second cumulative act budget is enforced on the current host; CPU timing is not a prediction
of GPU judging latency. Optional VLM availability is printed by the unchanged policy at load time.

Outputs per scene:

- `initial.json`: requested and settled physical poses, seat errors, safety settings.
- `policy.log`: each policy line prefixed with its observation step.
- `calls.jsonl`: policy phase, target, completion bookkeeping, emitted action chunks and latency.
- `states.jsonl`: `mjSTATE_INTEGRATION` as zlib/base64 `state_z`, controller state and engine seat measurements at every applied control step.
- `final.json`: exact final position/height/tilt/flat-alignment errors and tolerances, wrong-seat flags and safety peaks.
- Initial/final JPEGs, `events.json`, `result.json`; aggregate `results.json` and provenance `metadata.json` at the output root.

Replay a `state_z` using `mujoco.mj_setState` on an environment constructed with the same recipe,
engine and room, then `mj_forward`. The state captures physical reconstruction, not original judged state.
The harness distinguishes a historical log signature from terminal failure: a recovered misclassification
can occur in a successful episode. Report pass/fail for the reconstructed scene, and separately whether
the historical failure sequence actually appeared. A passing approximate scene does not prove the
original repetition is fixed.

## What the logs establish

Rep 2: both bore_m16 and hex_m30 changed in the goal image, but the first plan contained one goal.
The failure began before the first grasp, with the nut missing from the plan. The logs do not identify
the exact detector/planner filter. The new retry-bookkeeping fix only helps goals that were tracked;
whether the current planner now retains this nut obligation must be measured.

Rep 3: the first reported loss in run 158 followed laying the bolt down: the next grip was empty,
then the local search failed. The original landing position and contacts are not logged, so the precise
physical reason for that empty grasp cannot be recovered from the text alone.

Rep 4: run 158's close-up returned `nut_m24` at IoU 0.652 for the planned M30 nut, and the skill changed
the destination to hex_m24. This is direct evidence of destination retargeting; the source does not
prove which image feature caused the size error. The integration branch contains newer fixed-seat
and retry behavior, which the end-to-end run must evaluate.
