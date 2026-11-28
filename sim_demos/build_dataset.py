"""Build a LeRobot v3.0 dataset (lerobot==0.7.0) from raw episode pickles, in exactly the format of
w3joe/reality-check-dataset@v3.0, plus a sidecar episodes.json with seed, steps and Q per episode.

  python sim_demos/build_dataset.py --raw /data/sim_demos/raw --root /data/sim_demos/ds --repo-id ORG/NAME \
      [--paraphrase-frac 0.3]
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rcdemo.paraphrase import fixture_instruction, tray_instruction  # noqa: E402
from rcdemo.record import CAMERAS, Episode, decode_jpeg  # noqa: E402

JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint",
          "wrist_3_joint"]
FPS = 20
ROBOT_TYPE = "ur12e_robotiq_2f140"
FEATURES = {
    "observation.state": {"dtype": "float32", "shape": [7], "names": [*JOINTS, "gripper_opening"]},
    "observation.velocity": {"dtype": "float32", "shape": [6], "names": JOINTS},
    "action": {"dtype": "float32", "shape": [7], "names": [*JOINTS, "gripper_opening"]},
    "next.done": {"dtype": "bool", "shape": [1], "names": None},
    **{f"observation.images.{c}": {"dtype": "video", "shape": [360, 640, 3], "names": ["height", "width", "channels"]}
       for c in CAMERAS},
}


def instruction_for(ep: Episode, frac: float) -> tuple[str, str]:
    rng = random.Random(f"para:{ep.task_id}:{ep.seed}")
    if frac > 0 and rng.random() < frac:
        m = ep.meta
        if ep.task_id == "bolt_to_tray":
            return tray_instruction(ep.seed, m["part_id"], m["shape"], m["part_xy"], m["tray_xy"]), "paraphrase"
        if ep.task_id == "bolt_and_nut_to_fixture" and m.get("goals"):
            return fixture_instruction(ep.seed, m["goals"]), "paraphrase"
    return ep.instruction, "engine"


def main() -> None:
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, nargs="+", required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--paraphrase-frac", type=float, default=0.3)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    files = sorted(f for d in a.raw for f in d.glob("*.pkl"))
    if a.limit:
        files = files[: a.limit]
    ds = LeRobotDataset.create(
        repo_id=a.repo_id, fps=FPS, features=FEATURES, root=a.root, robot_type=ROBOT_TYPE, use_videos=True,
        image_writer_threads=4,
        rgb_encoder=RGBEncoderConfig(vcodec="h264", pix_fmt="yuv420p", g=2, crf=18, preset="veryfast"),
    )
    sidecar = []
    for f in files:
        with open(f, "rb") as fh:
            ep: Episode = pickle.load(fh)
        task, source = instruction_for(ep, a.paraphrase_frac)
        n = len(ep.action)
        for i in range(n):
            frame = {
                "observation.state": ep.state[i],
                "observation.velocity": ep.velocity[i],
                "action": ep.action[i],
                "next.done": np.array([i == n - 1]),
                "task": task,
            }
            for c in CAMERAS:
                frame[f"observation.images.{c}"] = decode_jpeg(ep.images[c][i])
            ds.add_frame(frame)
        ds.save_episode()
        sidecar.append({"episode_index": len(sidecar), "task_id": ep.task_id, "seed": ep.seed, "task": task,
                        "instruction_source": source, "engine_instruction": ep.instruction, **ep.meta})
        print(f"episode {len(sidecar) - 1}: {ep.task_id} seed {ep.seed} {n} frames Q={ep.meta.get('quality')} "
              f"[{source}] {task}", flush=True)
    ds.finalize()
    (a.root / "meta" / "sim_episodes.json").write_text(json.dumps(sidecar, indent=1))
    print(f"wrote {len(sidecar)} episodes to {a.root}", flush=True)


if __name__ == "__main__":
    main()
