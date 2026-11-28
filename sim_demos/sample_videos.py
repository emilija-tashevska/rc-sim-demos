"""Write a 3-camera (left | right | wrist) mp4 for raw episode pickles: python sim_demos/sample_videos.py OUT_DIR PKL..."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rcdemo.record import CAMERAS, decode_jpeg  # noqa: E402


def write(pkl: Path, out_dir: Path) -> Path:
    with open(pkl, "rb") as f:
        ep = pickle.load(f)
    out = out_dir / f"{pkl.stem}.mp4"
    with av.open(str(out), "w") as container:
        stream = container.add_stream("h264", rate=20)
        stream.width, stream.height, stream.pix_fmt = 960, 180, "yuv420p"
        for i in range(len(ep.action)):
            tiles = [Image.fromarray(decode_jpeg(ep.images[c][i])).resize((320, 180)) for c in CAMERAS]
            canvas = Image.new("RGB", (960, 180))
            for k, t in enumerate(tiles):
                canvas.paste(t, (320 * k, 0))
            ImageDraw.Draw(canvas).text((4, 4), f"{ep.instruction}  step {i}", fill=(255, 255, 0))
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.asarray(canvas), format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return out


if __name__ == "__main__":
    dst = Path(sys.argv[1])
    dst.mkdir(parents=True, exist_ok=True)
    for p in sys.argv[2:]:
        print(write(Path(p), dst))
