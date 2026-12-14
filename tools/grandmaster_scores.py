"""Pair Phase 6 JSONL decisions and evaluate experimental money cube policies.

Use 'compare' on two or more model files. Use 'cube' on the same positions
scored at several Janowski efficiencies, including 0.76. Use 'deep' on a
single cube run with 3-ply enabled. PR is mean rollout regret times 500.
"""

import argparse
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE = "2-ply base"
DEFAULT_X = 0.76


def read(path):
    results = defaultdict(dict)
    for line in path.read_text().splitlines():
        r = json.loads(line)
        key = (
            tuple(r["board"]),
            r["value"],
            r["owner"],
            tuple(r.get("dice", [])),
            r["kind"],
        )
        prior = results[key].get(r["tier"])
        if prior and prior["loss"] != r["loss"]:
            raise ValueError(f"{path} has conflicting grades for the same decision")
        results[key][r["tier"]] = r
    if not results:
        raise ValueError(f"no decisions in {path}")
    return dict(results)


def paired_pr(pairs):
    """Bootstrap whole boards, keeping correlated offers and takes together."""
    clusters = defaultdict(list)
    for board, first, second in pairs:
        clusters[board].append((first, second))
    if not clusters:
        raise ValueError("no paired decisions")
    # Keep the seeded bootstrap identical if files or decision order change.
    ordered = [sorted(clusters[board]) for board in sorted(clusters)]
    means = np.mean([pair for rows in ordered for pair in rows], axis=0) * 500
    sums = np.array([sum(a - b for a, b in rows) * 500 for rows in ordered])
    counts = np.array([len(rows) for rows in ordered])
    sample = np.random.default_rng(20261214).integers(
        len(counts), size=(4000, len(counts))
    )
    gains = sums[sample].sum(axis=1) / counts[sample].sum(axis=1)
    return {
        "boards": len(clusters),
        "decisions": int(counts.sum()),
        "pr": means.tolist(),
        "gain": float(means[0] - means[1]),
        "ci95": np.quantile(gains, [0.025, 0.975]).tolist(),
    }


def compare(files):
    common = set.intersection(*(set(file) for file in files))
    levels = ("0-ply", "1-ply", BASE, "2-ply clamp")
    groups = defaultdict(list)
    for key in sorted(common):
        if not all(
            file[key][level]["loss"] is not None for file in files for level in levels
        ):
            continue
        groups[key[-1]].append(key)
        groups[key[-1] + "/" + files[0][key][BASE]["suite"]].append(key)
    if not groups:
        raise ValueError("no common graded decisions")
    return {
        name: {
            "n": len(keys),
            **{
                level: [
                    500 * statistics.mean(file[k][level]["loss"] for k in keys)
                    for file in files
                ]
                for level in levels
            },
        }
        for name, keys in sorted(groups.items())
    }


def train_board(board):
    # Keep all decisions on a board in one split, independent of file order.
    return hashlib.sha256(bytes(n + 15 for n in board)).digest()[0] < 128


def cube(files, exclude):
    by_x = {}
    for file in files:
        entries = {
            k: v[BASE]
            for k, v in file.items()
            if k[-1] != "checker" and k[0] not in exclude
        }
        if not entries:
            raise ValueError("no unused cube decisions")
        (x,) = {r["x"] for r in entries.values()}
        if x in by_x or (by_x and entries.keys() != next(iter(by_x.values())).keys()):
            raise ValueError("require distinct X values on identical decisions")
        by_x[x] = entries
    if DEFAULT_X not in by_x or len(by_x) < 2:
        raise ValueError("cube calibration needs 0.76 and at least one alternative")
    base = by_x[DEFAULT_X]
    result = {}
    held_out = []
    for bar in (False, True):
        group = [k for k in base if bool(k[0][0] or k[0][-1]) == bar]
        fit = [k for k in group if train_board(k[0])]
        test = [k for k in group if not train_board(k[0])]
        if not fit or not test:
            raise ValueError("empty fit or holdout group")
        best = min(
            by_x,
            key=lambda x: (sum(by_x[x][k]["loss"] for k in fit), abs(x - DEFAULT_X)),
        )
        pairs = [(k[0], base[k]["loss"], by_x[best][k]["loss"]) for k in test]
        held_out.extend(pairs)
        result["bar" if bar else "no_bar"] = {
            "fit_decisions": len(fit),
            "selected_x": best,
            "held_out": paired_pr(pairs),
        }
    result["combined"] = paired_pr(held_out)
    return result


def deep(file):
    pairs = []
    expanded = set()
    for k, tiers in file.items():
        if k[-1] == "checker":
            continue
        r = tiers[BASE]
        # Compare with a pass (+1 in current cube units) as well as a take.
        close = min(abs(r["nd"] - min(r["dt"], 1.0)), abs(r["dt"] - 1.0)) < 0.06
        if close:
            expanded.add(k[0])
        alt = tiers["3-ply prototype"] if close else r
        pairs.append((k[0], r["loss"], alt["loss"]))
    return dict(expanded=len(expanded), **paired_pr(pairs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["compare", "cube", "deep"])
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument(
        "--exclude",
        type=Path,
        help="exclude previously examined boards from cube calibration",
    )
    args = parser.parse_args()
    files = [read(path) for path in args.files]
    if args.mode == "cube":
        excluded = {k[0] for k in read(args.exclude)} if args.exclude else set()
        result = cube(files, excluded)
    elif args.mode == "deep":
        if len(files) != 1:
            parser.error("deep expects one file")
        result = deep(files[0])
    else:
        result = compare(files)
    print(json.dumps(result, indent=2, allow_nan=False))
