"""Per-task comparison of two scripted_eval.py runs (each an --out dir with journals/*.result.json).

    python training/scripts/compare_eval.py ~/rc_eval/log/<old> ~/rc_eval/log/<new> [--label-old X --label-new Y]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(run: Path) -> dict[str, list[dict]]:
    by: dict[str, list[dict]] = {}
    for f in sorted((run / "journals").glob("*.result.json")):
        r = json.loads(f.read_text())
        by.setdefault(r["task"] + (" (regression)" if r.get("regression") else ""), []).append(r)
    return by


def stats(rs: list[dict] | None) -> tuple[str, float | None, int, int]:
    if not rs:
        return "-", None, 0, 0
    n = len(rs)
    return (f"{sum(r['success'] for r in rs)}/{n}", sum(r["score"] for r in rs) / n,
            sum(1 for r in rs if r.get("protective_stop")), sum(1 for r in rs if r.get("error")))


def compare(old: Path, new: Path, label_old: str, label_new: str) -> str:
    a, b = load(old), load(new)
    lines = [f"| task | succ {label_old} | succ {label_new} | pts {label_old} | pts {label_new} | Δ pts | "
             f"stops {label_old} → {label_new} | errors {label_new} |", "|---|---|---|---|---|---|---|---|"]
    tot = {"a": [], "b": []}
    for task in sorted(set(a) | set(b)):
        sa, pa, sta, _ = stats(a.get(task))
        sb, pb, stb, eb = stats(b.get(task))
        if not task.endswith("(regression)"):
            tot["a"] += a.get(task, [])
            tot["b"] += b.get(task, [])
        fmt = lambda p: "-" if p is None else f"{p:.1f}"  # noqa: E731
        d = "-" if pa is None or pb is None else f"{pb - pa:+.1f}"
        lines.append(f"| {task} | {sa} | {sb} | {fmt(pa)} | {fmt(pb)} | {d} | {sta} → {stb} | {eb} |")
    sa, pa, sta, _ = stats(tot["a"])
    sb, pb, stb, eb = stats(tot["b"])
    d = "-" if pa is None or pb is None else f"{pb - pa:+.2f}"
    lines.append(f"| **all (excl. regression)** | {sa} | {sb} | **{pa or 0:.2f}** | **{pb or 0:.2f}** | **{d}** | {sta} → {stb} | {eb} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("--label-old", default="old")
    ap.add_argument("--label-new", default="new")
    a = ap.parse_args()
    print(compare(a.old, a.new, a.label_old, a.label_new))


if __name__ == "__main__":
    main()
