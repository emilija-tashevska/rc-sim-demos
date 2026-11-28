"""Hidden-2 hunt: ~28 compact hidden-style packs (eval/hunt/) spanning legal part x seat x start pose x instruction
style, ordered/unordered, decoys, clutter, multi-part and stacking goals. Validated against the engine's TableTask.

    python training/hunt/make_hunt_packs.py [--check <engine dir>]
"""
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "eval" / "hunt"
LIE, LEAN, STAND, EDGE = {"lying": 1}, {"leaning": 1}, {"standing": 1}, {"on_edge": 1}
MIX = {"lying": 2, "leaning": 1, "standing": 1}
NUTMIX = {"lying": 3, "on_edge": 1}
# spawn slots well apart (the engine refuses packs whose jitter boxes can touch)
A, B, C = (0.60, -0.36), (0.86, -0.20), (0.56, -0.12)
FAR, NEAR, PLUSY = (0.92, -0.34), (0.47, -0.30), (0.62, 0.37)


def p(pid, kind, xy, pose=None, jit=(0.03, 0.03), yaw=180):
    sp = {"xy": list(xy), "jitter": list(jit), "yaw_deg": 0, "yaw_jitter_deg": yaw}
    if pose:
        sp["pose"] = pose
    return {"id": pid, "part": kind, "spawn": sp}


T = []


def task(tid, desc, instr, parts, goals, decoys=None, clutter=None, ordered=False, swap=False):
    t = {"task_id": tid, "kind": "tabletop", "visibility": "hidden", "wire_id": "2", "description": desc,
         "instructions": instr, "parts": parts, "goals": goals}
    if decoys:
        t["decoys"] = decoys
    if clutter:
        t["clutter"] = [{"part": c} for c in clutter]
    if ordered:
        t["ordered"] = True
    if swap:
        t["spawn_swap"] = True
    T.append(t)


ALLSEATS = ["tray", "bore_m16", "bore_m24", "bore_m30", "hex_m24", "hex_m30", "hex_m36"]
# --- single part, tray, every start pose / kind
task("u01_bolt_m16_standing_to_tray", "M16 bolt standing on its head -> tray", ["Put the bolt in the tray.",
     "Move the bolt into the tray."], [p("bolt", "bolt_m16x50", A, STAND)], [{"part": "bolt", "seat": "tray"}],
     clutter=["nut_m12", "washer_m16"])
task("u02_bolt_m24_leaning_to_tray", "M24 bolt leaning -> tray", ["Place the bolt in the tray."],
     [p("bolt", "bolt_m24x70", A, LEAN)], [{"part": "bolt", "seat": "tray"}], clutter=["nut_m16"])
task("u03_nut_on_edge_to_tray", "M30 nut on edge -> tray", ["Put the nut in the tray.", "Drop the nut into the tray."],
     [p("nut", "nut_m30", A, EDGE)], [{"part": "nut", "seat": "tray"}], clutter=["washer_m12"])
task("u04_small_washer_to_tray", "M20 washer -> tray, M33 washer decoy", ["Put the small washer in the tray.",
     "Place the smaller washer in the tray."], [p("w", "washer_m20", A), p("big", "washer_m33", B)],
     [{"part": "w", "seat": "tray"}], decoys=[{"part": "big", "not_in": ALLSEATS}], swap=True)
task("u05_nut_m36_to_tray_near_robot", "M36 nut close to the robot -> tray", ["Put the nut in the tray."],
     [p("nut", "nut_m36", NEAR, NUTMIX, (0.02, 0.02))], [{"part": "nut", "seat": "tray"}])
# --- pose goal (standing in tray)
task("u06_m16_standing_in_tray", "M16 bolt -> standing on its head in the tray", ["Stand the bolt upright in the tray."],
     [p("bolt", "bolt_m16x50", A, LIE)], [{"part": "bolt", "seat": "tray", "pose": "standing"}])
task("u07_m24_standing_in_tray", "M24 bolt -> standing in the tray", ["Put the bolt in the tray standing on its head."],
     [p("bolt", "bolt_m24x70", A, MIX)], [{"part": "bolt", "seat": "tray", "pose": "standing"}], clutter=["nut_m12"])
# --- bores / pockets with start poses
task("u08_standing_m30_to_bore", "M30 bolt starting upright -> bore_m30", ["Insert the bolt into the hole that matches its size."],
     [p("bolt", "bolt_m30x100", A, STAND)], [{"part": "bolt", "seat": "bore_m30"}])
task("u09_nut_m24_into_hex_m30", "swapped nut: M24 nut -> hex_m30", ["Put the nut in the middle hex pocket."],
     [p("nut", "nut_m24", A, NUTMIX)], [{"part": "nut", "seat": "hex_m30"}])
task("u10_nut_m30_into_hex_m36", "swapped nut: M30 nut -> hex_m36", ["Seat the nut in the largest hex pocket."],
     [p("nut", "nut_m30", A, NUTMIX)], [{"part": "nut", "seat": "hex_m36"}])
# --- washers over bores / stacks
task("u11_m33_washer_over_bore_m24", "M33 washer over bore_m24", ["Lay the washer over the middle hole."],
     [p("w", "washer_m33", A)], [{"part": "w", "seat": "bore_m24"}])
task("u12_m20_washer_over_bore_m16", "M20 washer over bore_m16", ["Place the washer over the hole that matches its size."],
     [p("w", "washer_m20", A)], [{"part": "w", "seat": "bore_m16"}], clutter=["nut_m12"])
task("u13_m30_bolt_through_washer", "M33 washer over bore_m30 then the M30 bolt through it",
     ["Put the washer over the largest hole and insert the bolt through it."],
     [p("w", "washer_m33", A), p("bolt", "bolt_m30x100", B, LIE)],
     [{"part": "w", "seat": "bore_m30"}, {"part": "bolt", "seat": "bore_m30", "on": "w"}], ordered=True)
task("u14_m20_washer_on_standing_m16", "M20 washer onto a standing M16 bolt",
     ["Slide the washer onto the standing bolt."], [p("bolt", "bolt_m16x50", B, STAND), p("w", "washer_m20", A)],
     [{"part": "w", "on": "bolt"}])
task("u15_washer_on_bolt_decoy", "M33 washer onto standing M30 bolt; M20 washer decoy",
     ["Put the big washer on the upright bolt."], [p("bolt", "bolt_m30x100", B, STAND), p("w", "washer_m33", A),
     p("small", "washer_m20", C)], [{"part": "w", "on": "bolt"}], decoys=[{"part": "small", "not_in": ALLSEATS}])
# --- multi part
task("u16_three_parts_to_tray", "bolt + nut + washer -> tray", ["Put all the parts in the tray.",
     "Clear the table into the tray."], [p("bolt", "bolt_m16x50", A, LIE), p("nut", "nut_m24", B, NUTMIX),
     p("w", "washer_m33", C)], [{"part": x, "seat": "tray"} for x in ("bolt", "nut", "w")])
task("u17_two_bolts_to_bores", "M16 and M24 bolts -> their bores", ["Insert both bolts into their matching holes."],
     [p("b16", "bolt_m16x50", A, LIE), p("b24", "bolt_m24x70", B, LIE)],
     [{"part": "b16", "seat": "bore_m16"}, {"part": "b24", "seat": "bore_m24"}])
task("u18_two_nuts_to_pockets", "M24 and M36 nuts -> their pockets", ["Seat each nut in its hex pocket."],
     [p("n24", "nut_m24", A, NUTMIX), p("n36", "nut_m36", B, NUTMIX)],
     [{"part": "n24", "seat": "hex_m24"}, {"part": "n36", "seat": "hex_m36"}])
task("u19_bolt_bore_nut_tray", "M24 bolt -> bore, M30 nut -> tray", ["Put the bolt in its hole and the nut in the tray."],
     [p("bolt", "bolt_m24x70", A, LIE), p("nut", "nut_m30", B, NUTMIX)],
     [{"part": "bolt", "seat": "bore_m24"}, {"part": "nut", "seat": "tray"}])
task("u20_nut_then_bolt_fixture_decoy", "public-fixture style: nut first, smaller bolt; M30 decoy bolt",
     ["Seat the nut in its hex pocket first, then insert the shorter bolt into its hole."],
     [p("small", "bolt_m16x50", A, LIE), p("large", "bolt_m30x100", B, LIE), p("nut", "nut_m24", C, NUTMIX)],
     [{"part": "nut", "seat": "hex_m24"}, {"part": "small", "seat": "bore_m16"}],
     decoys=[{"part": "large", "not_in": ALLSEATS}], ordered=True)
task("u21_three_goal_fixture", "bolt M30 -> bore, nut M30 -> pocket, washer -> tray",
     ["Put the bolt in its hole, the nut in its pocket and the washer in the tray."],
     [p("bolt", "bolt_m30x100", A, LIE), p("nut", "nut_m30", B, NUTMIX), p("w", "washer_m20", C)],
     [{"part": "bolt", "seat": "bore_m30"}, {"part": "nut", "seat": "hex_m30"}, {"part": "w", "seat": "tray"}])
# --- selectors / decoys
task("u22_nut_nearer_tray_to_tray", "two M24 nuts, the one nearer the tray -> tray",
     ["Put the nut nearer the tray in the tray."], [p("n1", "nut_m24", C, NUTMIX), p("n2", "nut_m24", FAR, NUTMIX)],
     [{"part": "n1", "seat": "tray"}], decoys=[{"part": "n2", "not_in": ALLSEATS}])
task("u23_larger_nut_to_pocket", "M24 + M36 nuts, larger -> hex_m36", ["Seat the bigger nut in its hex pocket."],
     [p("n24", "nut_m24", A, NUTMIX), p("n36", "nut_m36", B, NUTMIX)], [{"part": "n36", "seat": "hex_m36"}],
     decoys=[{"part": "n24", "not_in": ALLSEATS}], swap=True)
task("u24_middle_bolt_to_bore", "three bolts, middle-size -> bore_m24", ["Insert the medium bolt into its hole."],
     [p("b16", "bolt_m16x50", (0.56, -0.38), LIE, (0.02, 0.02)), p("b24", "bolt_m24x70", (0.80, -0.38), LIE, (0.02, 0.02)),
      p("b30", "bolt_m30x100", (0.88, -0.10), LIE, (0.02, 0.02))],
     [{"part": "b24", "seat": "bore_m24"}], decoys=[{"part": "b16", "not_in": ALLSEATS}, {"part": "b30", "not_in": ALLSEATS}])
task("u25_bolt_plus_y_to_bore", "M16 bolt on the +y side of the table -> bore_m16", ["Insert the bolt into its hole."],
     [p("bolt", "bolt_m16x50", PLUSY, LIE, (0.02, 0.02))], [{"part": "bolt", "seat": "bore_m16"}])
task("u26_negation_bolt_stays", "negation: washer + nut -> tray, bolt stays",
     ["Put the washer and the nut in the tray but leave the bolt."],
     [p("bolt", "bolt_m24x70", A, LIE), p("nut", "nut_m30", B, NUTMIX), p("w", "washer_m33", C)],
     [{"part": "nut", "seat": "tray"}, {"part": "w", "seat": "tray"}], decoys=[{"part": "bolt", "not_in": ALLSEATS}])
task("u27_heavy_clutter_nut_to_pocket", "M30 nut with 4 clutter parts -> hex_m30", ["Put the nut in its pocket."],
     [p("nut", "nut_m30", A, NUTMIX)], [{"part": "nut", "seat": "hex_m30"}],
     clutter=["nut_m12", "nut_m16", "washer_m16", "washer_m20"])
task("u28_ordered_nut_standing", "ordered: nut to tray first, then bolt standing in tray",
     ["First put the nut in the tray, then stand the bolt upright in the tray."],
     [p("nut", "nut_m24", B, NUTMIX), p("bolt", "bolt_m24x70", A, LIE)],
     [{"part": "nut", "seat": "tray"}, {"part": "bolt", "seat": "tray", "pose": "standing"}], ordered=True)

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if "--check" in sys.argv:
        sys.path.insert(0, sys.argv[sys.argv.index("--check") + 1])
        from rc_engine.tasks.tabletop import TableTask
    for t in T:
        if "--check" in sys.argv:
            try:
                TableTask.from_pack(t, OUT)
            except Exception as exc:  # noqa: BLE001
                print("BAD", t["task_id"], exc)
                continue
        (OUT / f"{t['task_id']}.json").write_text(json.dumps(t, indent=1))
    print(len(list(OUT.glob("*.json"))), "packs in", OUT)
