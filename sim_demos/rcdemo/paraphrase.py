"""Instruction paraphrases that name the part by kind, size or position (seeded, deterministic)."""
from __future__ import annotations

import random

import numpy as np

KIND = {"bolt": "bolt", "washer": "washer", "nut": "nut"}
SIZE = {
    "bolt_m30x100": ["M30 bolt", "M30x100 bolt", "large bolt", "100 mm bolt", "big hex bolt"],
    "washer_m33": ["M33 washer", "large washer", "flat washer", "round washer"],
}
TRAY_TEMPLATES = [
    "Put the {p} in the tray.", "Move the {p} into the tray.", "Pick up the {p} and drop it in the tray.",
    "Place the {p} inside the tray.", "Take the {p} {where} and put it in the tray.",
    "Grab the {p} {where} and set it down in the tray.", "Transfer the {p} to the tray.",
    "Can you put the {p} into the tray?", "The {p} {where} goes in the tray.",
    "Clear the {p} off the table into the tray.",
]


def where(part_xy: np.ndarray, tray_xy: np.ndarray) -> str:
    """Position phrase in the robot base frame (x away from the robot, y to its left)."""
    dx, dy = part_xy[0] - tray_xy[0], part_xy[1] - tray_xy[1]
    if abs(dy) >= abs(dx):
        return "on the left of the table" if part_xy[1] > tray_xy[1] else "on the right of the table"
    return "farther from the robot" if dx > 0 else "nearest the robot"


def tray_instruction(seed: int, part_id: str, shape: str, part_xy, tray_xy) -> str:
    rng = random.Random(f"{seed}:{part_id}")
    names = [KIND.get(shape, "part"), f"{KIND.get(shape, 'part')} on the table", *SIZE.get(part_id, [])]
    tmpl = rng.choice(TRAY_TEMPLATES)
    return tmpl.format(p=rng.choice(names), where=where(np.asarray(part_xy), np.asarray(tray_xy)))
