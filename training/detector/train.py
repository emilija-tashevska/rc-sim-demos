"""One-GPU Modal training; the human launches this file, never the coding agent.

modal run training/detector/train.py
modal run training/detector/train.py --dataset /path/to/detector-data --epochs 100

Without --dataset, use the dataset made by `modal run training/detector/make_data.py`.
Weights, checkpoints, dataset and evaluation survive in rc-detector-artifacts.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import zipfile

import modal

# Modal may import this entrypoint as /root/<name>.py instead of its repository path.
_SOURCE = Path(__file__).resolve()
REPO = (_SOURCE.parents[2] if len(_SOURCE.parents) > 2
        and (_SOURCE.parents[2] / "policy").is_dir() else Path("/repo"))
APP_NAME = "digital-twin-detector"
app = modal.App(APP_NAME)
volume = modal.Volume.from_name("rc-detector-artifacts", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libegl1", "libgl1", "libgles2", "libegl-mesa0", "libgl1-mesa-dri", "libglib2.0-0")
    .pip_install("ultralytics==8.4.216", "torch==2.14.0", "mujoco==4.0.1", "numpy", "scipy",
                 "opencv-python-headless", "pillow", "onnx", "onnxruntime", "onnxslim")
    .env({"MUJOCO_GL": "egl", "PYTHONUNBUFFERED": "1", "LP_NUM_THREADS": "4",
          "YOLO_CONFIG_DIR": "/tmp/yolo", "MPLCONFIGDIR": "/tmp/mpl"})
    .add_local_dir(str(REPO / "policy"), "/repo/policy")
    .add_local_dir(str(REPO / "training/detector"), "/repo/training/detector")
    .add_local_file(str(REPO / "training/scripts/build_eval_engine.py"), "/repo/training/scripts/build_eval_engine.py")
    .add_local_dir(str(REPO / "twin"), "/repo/twin")
)


def check_dataset(root):
    """Reject absent labels, split leakage, truncated runs, and class/schema mismatches."""
    root = Path(root)
    config = json.loads((root / "config.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    seen, counts = {}, {"train": 0, "val": 0, "test": 0}
    records = [json.loads(line) for line in (root / "manifest.jsonl").read_text().splitlines()]
    if summary["images"] != len(records):
        raise ValueError("Incomplete dataset")
    image_names = set()
    for row in records:
        if row["image"] in image_names:
            raise ValueError("Duplicate image")
        image_names.add(row["image"])
        split = row["split"]
        if seen.setdefault(row["seed"], split) != split:
            raise ValueError("Seed leakage across splits")
        counts[split] += 1
        image_path = root / row["image"]
        if not image_path.is_file() or not (root / row["truth"]).is_file():
            raise ValueError(f"Missing image/truth: {row}")
        for task in ("seg", "pose"):
            label = root / task / "labels" / split / f"{image_path.stem}.txt"
            if not label.is_file():
                raise ValueError(f"Missing label {label}")
    if any(n == 0 for n in counts.values()):
        raise ValueError(f"Need train/val/test seeds; found {counts}. Increase --seeds.")
    # Paths baked on a laptop do not work after upload. Rebase YAML and shared-image links.
    for task in ("seg", "pose"):
        yaml = root / f"{task}.yaml"
        data = json.loads(yaml.read_text())
        data["path"] = str(root / task)
        yaml.write_text(json.dumps(data, indent=2))
        for split in counts:
            link = root / task / "images" / split
            if not link.exists():
                if link.is_symlink():
                    link.unlink()
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(Path("../../images") / split, target_is_directory=True)
    return config, counts


def pack_models(seg, pose, out, imgsz=(384, 640), backend="onnx", confidence=.25):
    """Write an upload-ready folder; detector.pt contains both models and all metadata.

    Upload the contents of ``out`` to the HF snapshot root, so the policy sees
    /weights/detector.pt. No checkpoint paths or external model files are needed.
    """
    from ultralytics import YOLO
    seg, pose, out = Path(seg), Path(pose), Path(out)
    repo = Path("/repo") if Path("/repo/twin").exists() else REPO
    manifest = json.loads((repo / "twin/rc_engine/assets/fasteners/manifest.json").read_text())
    fields = ("kind", "diameter", "length", "head_height", "across_flats", "thickness", "hole", "inner_diameter", "outer_diameter")
    catalogue = {Path(p["file"]).stem: {k: p[k] for k in fields if k in p} for p in manifest["parts"]}
    snames, pnames = YOLO(str(seg)).names, YOLO(str(pose)).names
    if sorted(snames.values()) != sorted(catalogue):
        raise ValueError("Segmentation classes do not match the complete fastener catalogue")
    expected = sorted(f"{c}__{p}" for c in catalogue for p in ("lying", "standing", "leaning"))
    if sorted(pnames.values()) != expected:
        raise ValueError("Pose classes do not match the expected kind/posture schema")
    files = {}
    for name, checkpoint in (("segment", seg), ("pose", pose)):
        path = checkpoint
        if backend == "onnx":
            path = Path(YOLO(str(checkpoint)).export(format="onnx", imgsz=list(imgsz), dynamic=False,
                                                  simplify=True, opset=17, device="cpu", half=False))
        files[f"{name}.{path.suffix.lstrip('.')}"] = path
    meta = {"format": "digital-twin-detector-v1", "backend": backend, "ultralytics": "8.4.216",
            "imgsz": list(imgsz), "confidence": confidence, "catalogue": catalogue,
            "seg_names": snames, "pose_names": pnames,
            "sha256": {n: hashlib.sha256(p.read_bytes()).hexdigest() for n, p in files.items()}}
    out.mkdir(parents=True, exist_ok=True)
    bundle_path = out / "detector.pt"
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_STORED) as bundle:
        bundle.writestr("metadata.json", json.dumps(meta))
        for name, path in files.items():
            bundle.write(path, name)
    return bundle_path


@app.function(image=image, gpu=os.environ.get("DETECTOR_GPU", "A10G"), cpu=8, memory=32768, timeout=24 * 3600, volumes={"/artifacts": volume})
def train_gpu(run: str, epochs: int, batch: int, pretrained: bool, resume: bool):
    volume.reload()
    from ultralytics import YOLO
    root = Path("/artifacts") / run
    config, counts = check_dataset(root / "data")
    print(f"Dataset {counts}; classes {config['classes']}", flush=True)
    checkpoints = []
    for task, suffix in (("seg", "seg"), ("pose", "pose")):
        done = root / "runs" / task / "completed.json"
        last = root / "runs" / task / "weights/last.pt"
        if resume and done.is_file():
            best = root / "runs" / task / "weights/best.pt"
            if not best.is_file():
                raise RuntimeError(f"Completed {task} run is missing best.pt")
            checkpoints.append(best)
            continue
        if not resume and last.exists():
            raise RuntimeError(f"Existing {task} checkpoint; use --resume or a new --run name")
        if resume and last.is_file():
            model = YOLO(str(last))
            options = {"resume": True}
        else:
            model = YOLO(f"yolo11n-{suffix}.pt" if pretrained else f"yolo11n-{suffix}.yaml")
            options = dict(data=str(root / "data" / f"{task}.yaml"), epochs=epochs, imgsz=640,
                           batch=batch, device=0, workers=4, cache=False, project=str(root / "runs"),
                           name=task, exist_ok=True, seed=713, deterministic=True, patience=20,
                           optimizer="AdamW", lr0=.001, amp=True, save_period=5, plots=True,
                           # Size and physical pose matter. Avoid aggressive scale/mosaic and
                           # pose flips/rotations that break the canonical camera-right nut flat.
                           mosaic=0, mixup=0, copy_paste=0, degrees=0, perspective=0, shear=0,
                           fliplr=0, flipud=0, scale=.15, translate=.05, hsv_h=.01, hsv_s=.15, hsv_v=.2,
                           mask_ratio=1, overlap_mask=False)
        model.add_callback("on_model_save", lambda trainer: volume.commit())
        model.train(**options)
        best = Path(model.trainer.best)
        if not best.is_file():
            raise RuntimeError(f"Training produced no checkpoint: {task}")
        done.write_text(json.dumps({"best": str(best), "epochs_requested": epochs}))
        checkpoints.append(best)
        volume.commit()
    bundle = pack_models(*checkpoints, root / "weights")
    volume.commit()
    return str(bundle)


@app.function(image=image, cpu=4, memory=8192, timeout=3600, volumes={"/artifacts": volume})
def evaluate_cpu(run: str):
    volume.reload()
    root = Path("/artifacts") / run
    try:
        subprocess.run([sys.executable, "/repo/training/detector/eval.py", "--data", str(root / "data"),
                        "--weights", str(root / "weights/detector.pt"), "--out", str(root / "evaluation"),
                        "--latency-limit-ms", "100"], check=True)
    finally:
        volume.commit()  # preserve the report even when the CPU latency gate fails
    return (root / "evaluation/results.md").read_text()


@app.local_entrypoint()
def main(dataset: str = "", run: str = "detector-v1", epochs: int = 100,
         batch: int = 32, pretrained: bool = True, resume: bool = False, out: str = ""):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", run):
        raise ValueError("--run must contain only letters, numbers, _ and -")
    if dataset:
        root = Path(dataset).resolve()
        # Upload only real files; reconstruct shared-image symlinks on the remote filesystem.
        check_dataset(root)
        with volume.batch_upload(force=True) as upload:
            for folder in ("images", "masks", "truth", "seg/labels", "pose/labels"):
                upload.put_directory(root / folder, f"/{run}/data/{folder}")
            for name in ("config.json", "manifest.jsonl", "summary.json", "seg.yaml", "pose.yaml"):
                upload.put_file(root / name, f"/{run}/data/{name}")
    path = train_gpu.remote(run, epochs, batch, pretrained, resume)
    print(evaluate_cpu.remote(run))
    print(f"Weights: {path}; upload this folder to the HF snapshot root:\n"
          f"modal volume get rc-detector-artifacts {run}/weights ./detector-weights")
    if out:
        target = Path(out)
        target.mkdir(parents=True, exist_ok=True)
        with (target / "detector.pt").open("wb") as f:
            for chunk in volume.read_file(f"{run}/weights/detector.pt"):
                f.write(chunk)
