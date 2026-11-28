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


FIX_SIZE = {
    "bolt_m16x50": ["M16 bolt", "M16x50 bolt", "small bolt", "50 mm bolt", "short bolt"],
    "nut_m30": ["M30 nut", "hex nut", "large nut", "nut"],
}
FIX_BOLT_SEAT = ["matching round hole", "M16 hole", "hole that fits it", "round bore on the fixture"]
FIX_NUT_SEAT = ["matching hexagonal pocket", "hex pocket that fits it", "M30 pocket", "hexagonal recess on the fixture"]
FIX_TEMPLATES = [
    "Insert the {b} into the {bs} and seat the {n} in the {ns}.",
    "Put the {n} in the {ns}, then the {b} in the {bs}.",
    "Seat the {n} in the {ns} and insert the {b} into the {bs}; leave the other bolt alone.",
    "Place the {b} in the {bs} and the {n} in the {ns}.",
    "Fit the {n} into the {ns} and drop the {b} into the {bs}.",
]


def fixture_instruction(seed: int, goals: list[dict]) -> str:
    """Paraphrase for bolt_and_nut_to_fixture; goals are [{"part_id": ..., ...}] for the bolt and the nut."""
    rng = random.Random(f"{seed}:fixture")
    bolt = next(g["part_id"] for g in goals if g["part_id"].startswith("bolt"))
    nut = next(g["part_id"] for g in goals if g["part_id"].startswith("nut"))
    return rng.choice(FIX_TEMPLATES).format(
        b=rng.choice(FIX_SIZE.get(bolt, ["bolt"])), bs=rng.choice(FIX_BOLT_SEAT),
        n=rng.choice(FIX_SIZE.get(nut, ["nut"])), ns=rng.choice(FIX_NUT_SEAT))
