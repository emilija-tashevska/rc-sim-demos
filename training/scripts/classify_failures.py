"""Classify local suite failures, with physics replay when state_z was recorded.

python training/scripts/classify_failures.py /path/to/suite [--engine-dir /path/to/engine]
Writes failures.json and failures.md under <suite>/failure-analysis by default.
No rendering, network, policy execution, or modification of source journals.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys
import zlib

import numpy as np

REPO = next((p for p in Path(__file__).resolve().parents if (p / "twin/rc_engine").is_dir()), Path("/repo"))
CAUSES = ("wrong part", "grasp missed", "dropped in transit", "placed but not seated",
          "protective stop", "ran out of time", "planner had no goal")


def read_journal(path):
    """Accept scripted_eval's small journal and the runner's engine_response format."""
    meta, steps, states, commands, issues = {}, [], {}, {}, []
    if not path.is_file():
        return meta, steps, states, commands, [f"missing journal: {path.name}"]
    with path.open() as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("record is not an object")
            except (ValueError, UnicodeError) as exc:
                issues.append(f"{path.name}:{line_no}: invalid JSON ({exc})")
                continue
            if row.get("type") in ("start", "episode_start"):
                meta.update(row)
            response = row.get("response") or {}
            if not isinstance(response, dict):
                continue
            snapshot = row.get("simulator_state") or response.get("simulator_state")
            if snapshot is None and "state_z" in row:
                snapshot = row
            if isinstance(snapshot, dict) and ("state_z" in snapshot or "state" in snapshot):
                state = dict(snapshot)
                state["_info"] = response.get("info") or row.get("info") or {}
                if "gripper_command" in row:
                    commands[int(state["step"])] = float(row["gripper_command"])
                states[int(state["step"])] = state
            if row.get("type") == "step":
                steps.append({k: row[k] for k in ("step", "gripper", "doneness", "score", "protective_stop") if k in row})
                action = row.get("action") or {}
                actions = action.get("actions", [action])
                for i, a in enumerate(actions):
                    if "gripper" in a:
                        commands[int(row.get("step", 0)) + i + 1] = float(a["gripper"])
                if "gripper" in row:  # scripted_eval records the command after the chunk
                    commands[int(row["step"])] = float(row["gripper"])
    return meta, steps, states, commands, issues


def unpack_state(snapshot, expected):
    """Runner state_z = base64(zlib(little-endian float64 mjSTATE_INTEGRATION))."""
    if snapshot.get("state_spec", "mjSTATE_INTEGRATION") != "mjSTATE_INTEGRATION":
        raise ValueError("unsupported state_spec")
    if "state_z" in snapshot:
        compressed = base64.b64decode(snapshot["state_z"], validate=True)
        decoder = zlib.decompressobj()
        raw = decoder.decompress(compressed, expected * 8 + 1)
        if len(raw) != expected * 8 or not decoder.eof or decoder.unused_data:
            raise ValueError(f"state length/encoding mismatch; expected {expected} float64 values")
        state = np.frombuffer(raw, dtype="<f8").copy()
    else:
        state = np.asarray(snapshot["state"], dtype=float)
    if state.shape != (expected,) or not np.isfinite(state).all():
        raise ValueError(f"invalid state; expected {expected} finite values")
    if "state_n" in snapshot and snapshot["state_n"] != expected:
        raise ValueError("state_n does not match the replay model")
    return state


def load_engine(engine_dir):
    engine_dir = Path(engine_dir).resolve()
    if not (engine_dir / "rc_engine").is_dir():
        raise ValueError(f"rc_engine not found in {engine_dir}")
    already = sys.modules.get("rc_engine")
    if already and Path(already.__file__).resolve().parent != engine_dir / "rc_engine":
        raise ValueError("a different rc_engine is already imported; use a fresh process")
    sys.path.insert(0, str(engine_dir))
    import mujoco
    return mujoco


def make_replay_env(task, seed, profile, pack):
    from rc_engine.tasks import make_env
    from rc_engine.tasks.tabletop import TableTask, TabletopEnv
    from rc_engine.tasks.variation import load_eval_profile
    load_eval_profile(pack)
    path = pack / f"{task}.json"
    env = TabletopEnv(TableTask.from_pack(json.loads(path.read_text()), pack)) if path.is_file() else make_env(task)
    env.render = False  # before reset: never create a GL context
    env.reset(seed, options={"profile": profile})
    return env


def replay_episode(record, snapshots, commands, engine_dir, pack):
    """Restore every available state; scorer measurements use the recorded fixture mocap."""
    mj = load_engine(engine_dir)
    from rc_engine.tasks.fixture import FIXTURE_SPEC, FixturePose, seats_for
    from rc_engine.tasks.tabletop import Decoy
    first = snapshots[min(snapshots)]
    episode = first.get("episode") or {}
    seed = int(record["seed"])
    profile = episode.get("profile", record.get("profile", "public"))
    if episode.get("seed", seed) != seed:
        raise ValueError("snapshot seed differs from results.json")
    env = make_replay_env(record["task"], seed, profile, pack)
    try:
        initial = {n: env.part_pose(n)[0] for n in env.part_body}
        traces, frames = {n: [] for n in env.part_body}, []
        command_steps = sorted(commands)
        for step, snapshot in sorted(snapshots.items()):
            if snapshot.get("variant", env.variant) != env.variant:
                raise ValueError("snapshot variant differs from reset seed")
            if snapshot.get("room", env.episode.room) != env.episode.room:
                raise ValueError("snapshot room differs from replay profile/seed")
            if "parts" in snapshot and snapshot["parts"] != [p.name for p in env.task.parts]:
                raise ValueError("snapshot part order differs from replay model")
            m, d = env.model, env.data
            state = unpack_state(snapshot, mj.mj_stateSize(m, mj.mjtState.mjSTATE_INTEGRATION))
            mj.mj_resetData(m, d)
            mj.mj_setState(m, d, state, mj.mjtState.mjSTATE_INTEGRATION)
            mj.mj_forward(m, d)
            env.step_count = int(step)
            pos, quat = d.mocap_pos[env.fixture_mocap], d.mocap_quat[env.fixture_mocap]
            yaw = math.atan2(2 * (quat[0]*quat[3]+quat[1]*quat[2]), 1-2*(quat[2]**2+quat[3]**2))
            env.fixture_pose = FixturePose(float(pos[0]), float(pos[1]), yaw)
            env.seats = seats_for(env.task.fixture_spec or FIXTURE_SPEC, env.fixture_pose)
            if "start_dist" in snapshot:
                if len(snapshot["start_dist"]) != len(env.task.goals):
                    raise ValueError("start_dist length differs from task")
                env._start_dist = list(snapshot["start_dist"])
            if "goal_first_met" in snapshot:
                if len(snapshot["goal_first_met"]) != len(env.task.goals):
                    raise ValueError("goal_first_met length differs from task")
                env._first_met = list(snapshot["goal_first_met"])
            else:
                for i, goal in enumerate(env.task.goals):
                    if env._first_met[i] < 0 and env._goal_ok(goal):
                        env._first_met[i] = step  # sampled history, reported as such below
            if "clutter" in snapshot:
                active = snapshot["clutter"]
                if any(n not in env.part_body for n in active):
                    raise ValueError("snapshot clutter missing from replay model")
                seats = tuple(sorted({g.seat for g in env.task.goals if g.seat}))
                env._clutter_decoys = tuple(Decoy(n, seats) for n in active)
            ev = env.evaluate()
            pad_contacts = set()
            for contact in d.contact[:d.ncon]:
                for a, b in ((int(contact.geom1), int(contact.geom2)), (int(contact.geom2), int(contact.geom1))):
                    geom_name = m.geom(a).name or ""
                    body_name = m.body(int(m.geom_bodyid[a])).name or ""
                    if env._robot_geom[a] and "pad" in (geom_name + body_name) and b in env._geom_part:
                        pad_contacts.add(env._geom_part[b])
            eligible = [s for s in command_steps if s <= step]
            cmd = commands[eligible[-1]] if eligible else None
            goals = []
            slots = env._tray_slots()
            for gs in ev.goals:
                g = gs.goal
                measures = env.goal_measures(g)
                p, _ = env.part_pose(g.part)
                ideal, _ = env.seated_pose(g, *slots.get(g.part, (0, 1)))
                goals.append(dict(part=g.part, seat=g.seat, on=g.on, met=gs.met,
                                  pose_ok=gs.pose_ok, released=gs.released, at_rest=gs.at_rest,
                                  wrong_seat=gs.wrong_seat, distance_mm=gs.distance * 1000,
                                  centre_xy_error_mm=float(np.linalg.norm(p[:2]-ideal[:2])*1000),
                                  centre_height_error_mm=float((p[2]-ideal[2])*1000),
                                  measures=None if measures is None else [dict(label=v.label,
                                      error=v.err * (180/math.pi if v.label.endswith(("tilt", "flat alignment")) else 1000),
                                      tolerance=v.tol * (180/math.pi if v.label.endswith(("tilt", "flat alignment")) else 1000),
                                      unit="deg" if v.label.endswith(("tilt", "flat alignment")) else "mm") for v in measures]))
            frames.append(dict(step=step, command=cmd, goals=goals, violations=ev.violations,
                               order_ok=ev.order_ok, protective_stop=snapshot.get("_info", {}).get("protective_stop")))
            for name in env.part_body:
                p, _ = env.part_pose(name)
                traces[name].append(dict(step=step, position=p.tolist(), lift_mm=float((p[2]-initial[name][2])*1000),
                                         moved_mm=float(np.linalg.norm(p-initial[name])*1000),
                                         pad_contact=name in pad_contacts, command=cmd,
                                         grip_distance_mm=float(np.linalg.norm(d.site_xpos[env.tip]-p)*1000)))
        return dict(frames=frames, traces=traces, required_parts=[g.part for g in env.task.goals],
                    support_parts=[g.on for g in env.task.goals if g.on],
                    steps=len(frames), final_step=frames[-1]["step"],
                    max_step_gap=max([b["step"]-a["step"] for a,b in zip(frames, frames[1:])] or [0]),
                    exact_order_history=all("goal_first_met" in s for s in snapshots.values()))
    finally:
        env.close()


def log_signals(log):
    """Policy beliefs are hints; a guessed kind or 'grasp ok' is not physics truth."""
    lines = log.splitlines()
    empty, miss, acquired, release = -1, -1, -1, -1
    for i, line in enumerate(lines):
        match = re.search(r"plan \((\d+)/(\d+) placed\): (.*)", line)
        if match:
            placed, total = map(int, match.group(1, 2))
            empty = i if match[3] == "(none)" and (total == 0 or placed < total) else -1
        if re.search(r"grasp missed|no head in the grip|closed wider than the head", line):
            miss = i
        if re.search(r"grasp ok|holding the nut|bolt released over", line):
            acquired = i
        if "bolt released over" in line:
            release = i
    return dict(empty=empty, miss=miss, acquired=acquired, release=release, lines=lines)


def diagnose(record, log, steps, replay=None):
    """One primary label, plus evidence/confidence; terminal-only timeout is explicit."""
    def result(cause, confidence, evidence, **extra):
        return dict(cause=cause, confidence=confidence, evidence=evidence, **extra)
    stop = record.get("protective_stop") or next((s.get("protective_stop") for s in steps if s.get("protective_stop")), None)
    if not stop and replay:
        stop = next((f["protective_stop"] for f in replay["frames"] if f["protective_stop"]), None)
    if stop:
        return result("protective stop", "confirmed", [f"recorded protective stop: {stop}"])
    signals = log_signals(log)
    if replay:
        final = replay["frames"][-1]
        if any(v.startswith("decoy ") for v in final["violations"]):
            return result("wrong part", "physics", final["violations"])
        unmet = [g for g in final["goals"] if not g["met"]]
        for g in unmet:
            if g["wrong_seat"]:
                return result("placed but not seated", "physics", [f"{g['part']} occupies wrong seat {g['wrong_seat']}"], part=g["part"])
            trace = replay["traces"][g["part"]]
            held = [t for t in trace if t["pad_contact"] and t["lift_mm"] >= 15]
            near = g["distance_mm"] <= 40 and max(t["moved_mm"] for t in trace) >= 10
            if near and g["released"]:
                return result("placed but not seated", "physics", [f"{g['part']} moved, released within 40 mm of target, and fails a goal test"], part=g["part"])
            if held:
                last_held = held[-1]
                later = [t for t in trace if t["step"] > last_held["step"]]
                dropped = [t for t in later if not t["pad_contact"] and t["command"] is not None and t["command"] < .5
                           and t["position"][2] < last_held["position"][2] - .015]
                if dropped and g["distance_mm"] > 40:
                    return result("dropped in transit", "physics", [f"{g['part']} had pad contact while lifted, then fell ≥15 mm away from the target with a closed command"], part=g["part"])
        nong = set(replay["traces"]) - set(replay["required_parts"]) - set(replay["support_parts"])
        for name in sorted(nong):
            carried = any(t["pad_contact"] and t["lift_mm"] >= 15 for t in replay["traces"][name])
            if carried and unmet and all(max(t["moved_mm"] for t in replay["traces"][g["part"]]) < 10 for g in unmet):
                return result("wrong part", "inferred", [f"non-goal {name} was lifted in pad contact while all unfinished goal parts remained within 10 mm of their starts"])
        if not final["order_ok"]:
            return result("placed but not seated", "physics" if replay["exact_order_history"] else "inferred",
                          ["Placement order violated (this label includes failure to meet the task's placement contract).", *final["violations"]])
        for g in unmet:
            trace = replay["traces"][g["part"]]
            attempted = any(t["command"] is not None and t["command"] < .5 and t["grip_distance_mm"] < 100 for t in trace)
            held = any(t["pad_contact"] and t["lift_mm"] >= 15 for t in trace)
            if attempted and not held and max(t["lift_mm"] for t in trace) < 15:
                return result("grasp missed", "inferred", [f"closed command within 100 mm of {g['part']}; no sampled lift ≥15 mm or carry"], part=g["part"])
    if signals["empty"] >= 0 and signals["empty"] > signals["acquired"]:
        return result("planner had no goal", "log", [signals["lines"][signals["empty"]]])
    if signals["miss"] > signals["acquired"]:
        return result("grasp missed", "log", [signals["lines"][signals["miss"]]])
    if not replay and signals["release"] >= 0 and signals["release"] == signals["acquired"]:
        return result("placed but not seated", "inferred", [signals["lines"][signals["release"]],
                      "Policy reports release, but task did not finish. No state proves that it held/released the correct part; a missed grasp or transit drop remains possible."])
    if record.get("steps", 0) >= record.get("step_budget", 1200) or record.get("end_reason") in ("step_limit", "act_budget_exceeded"):
        return result("ran out of time", "terminal only", ["Episode exhausted its step/request budget; evidence is insufficient to identify the underlying manipulation failure."])
    # Do not force crashes, corrupt journals or short interrupted runs into a false diagnosis.
    return result(None, "unresolved", [record.get("error") or "No supported cause in the seven-label taxonomy; episode may be interrupted."])


def locate_journal(root, record):
    stem = f"{record['task']}__s{record['seed']}"
    if record.get("profile", "public") not in ("eval", "public"):
        stem += "__" + record["profile"]
    preferred = root / "journals" / (stem + ".jsonl")
    if preferred.exists():
        return preferred
    if record.get("journal"):
        return root / record["journal"]
    # Runner journals are episode-N, so match metadata rather than guessing file order.
    for path in sorted((root / "journals").glob("episode-*.jsonl")):
        with path.open() as stream:
            for line in stream:
                if '"episode_start"' not in line[:100]:
                    continue
                try:
                    meta = json.loads(line)
                except ValueError:
                    continue
                if meta.get("task_id") == record["task"] and meta.get("seed") == record["seed"]:
                    return path
                break
    return preferred


def classify_suite(root, out, engine_dir=None, pack=None):
    source = json.loads((root / "results.json").read_text())
    episodes = source if isinstance(source, list) else source["episodes"]
    meta = {} if isinstance(source, list) else source.get("meta", {})
    pack = Path(pack or meta.get("pack") or REPO / "eval/hidden_suite").resolve()
    engine_dir = engine_dir or meta.get("engine") or REPO / "twin"
    rows = []
    for record in episodes:
        if record.get("success"):
            continue
        record = dict(record)
        if "task" not in record:
            record["task"] = record["task_id"]
        task_path = pack / (record["task"] + ".json")
        if "step_budget" not in record and task_path.is_file():
            seconds = json.loads(task_path.read_text()).get("episode_seconds", 60)
            record["step_budget"] = min(1200, round(seconds * 20))
        path = locate_journal(root, record)
        jm, steps, states, commands, issues = read_journal(path)
        sidecar = path.with_suffix(".states.jsonl")
        if sidecar.exists():
            _, _, extra, cmds, warnings = read_journal(sidecar)
            states.update(extra); commands.update(cmds); issues.extend(warnings)
        text = path.with_suffix(".log").read_text() if path.with_suffix(".log").is_file() else ""
        replay, replay_error = None, None
        if states:
            try:
                replay = replay_episode(record, states, commands, engine_dir, pack)
                if replay["final_step"] != record["steps"]:
                    raise ValueError(f"last snapshot step {replay['final_step']} != episode end {record['steps']}")
                if replay["max_step_gap"] > 1:
                    issues.append(f"Snapshot gaps up to {replay['max_step_gap']} steps; short contacts/drops may be missed.")
                if not replay["exact_order_history"]:
                    issues.append("goal_first_met not recorded in every snapshot; order history is reconstructed from samples.")
            except Exception as exc:  # a failed replay is reported, never silently treated as physics evidence
                replay_error = f"{type(exc).__name__}: {exc}"
                replay = None
        else:
            issues.append("No state_z/state snapshots. Positions, heights, angles and contacts are unavailable.")
        diagnosis = diagnose(record, text, steps, replay)
        rows.append(dict(task=record["task"], seed=record["seed"], profile=record.get("profile", jm.get("profile")),
                         score=record.get("score"), steps=record.get("steps"), **diagnosis,
                         snapshots=len(states), replayed=bool(replay), replay_error=replay_error, issues=issues,
                         max_step_gap=None if replay is None else replay["max_step_gap"],
                         exact_order_history=None if replay is None else replay["exact_order_history"],
                         goal_errors=None if replay is None else replay["frames"][-1]["goals"]))
    report = render_report(episodes, rows)
    out.mkdir(parents=True, exist_ok=True)
    (out / "failures.json").write_text(json.dumps(dict(source=meta, engine=str(engine_dir), pack=str(pack),
        episodes=len(episodes), failed=len(rows), labels=list(CAUSES), failures=rows), indent=2, allow_nan=False) + "\n")
    (out / "failures.md").write_text(report)
    print(report)
    return rows


def render_report(episodes, rows):
    lines = ["| Task | Success / total | Wrong part | Grasp missed | Dropped | Not seated | Stop | Time | No goal | Unresolved | Replayed failures |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for task in sorted({r.get("task", r.get("task_id")) for r in episodes}):
        all_rows = [r for r in episodes if r.get("task", r.get("task_id")) == task]
        failed = [r for r in rows if r["task"] == task]
        count = Counter(r["cause"] for r in failed)
        lines.append(f"| {task} | {sum(bool(r.get('success')) for r in all_rows)}/{len(all_rows)} | " +
                     " | ".join(str(count[c]) for c in (*CAUSES, None)) + f" | {sum(r['replayed'] for r in failed)}/{len(failed)} |")
    lines += ["", "Labels have explicit confidence: physics/confirmed, log, inferred, terminal only, or unresolved. "
              "An inferred release failure is not a verified placement. Time is a terminal outcome when the root cause is unknown. "
              "Missing state is never replaced with a reset scene or a guessed millimetre error.", "",
              "| Task / seed | Cause | Evidence level | Evidence / offsets |", "|---|---|---|---|"]
    for r in rows:
        evidence = list(r["evidence"])
        for g in r["goal_errors"] or []:
            if g["met"]:
                continue
            measures = g["measures"]
            values = "; ".join(f"{m['label']} {m['error']:.2f}/{m['tolerance']:.2f} {m['unit']}" for m in measures or [])
            evidence.append(f"{g['part']}: centre XY {g['centre_xy_error_mm']:.2f} mm, signed height {g['centre_height_error_mm']:.2f} mm; {values or 'untoleranced test failed'}")
        if r["replay_error"]:
            evidence.append("Replay failed: " + r["replay_error"])
        if not r["replayed"]:
            evidence.append("Physical offsets unavailable.")
        text = " ".join(evidence).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {r['task']} / {r['seed']} | {r['cause'] or 'unresolved'} | {r['confidence']} | {text} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("suite", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--engine-dir", type=Path, help="exact engine used for recording (default: results metadata)")
    ap.add_argument("--pack", type=Path, help="pack directory used in the run")
    args = ap.parse_args()
    classify_suite(args.suite, args.out or args.suite / "failure-analysis", args.engine_dir, args.pack)


if __name__ == "__main__":
    main()
