"""Trace the prior 200+ pip misses and keep its unused reserve for the final test."""

import argparse
import json
import shutil
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.grandmaster_contact import BASE, digest, load_blocked, pip_count, read, state


def prepare(prior, dest):
    """Only previously scored positions can enter the explanatory sample."""
    load_blocked(prior)
    src = prior / "d"
    names = [
        "wide",
        "731021-control",
        "731021-expert",
        "731022-control",
        "731022-expert",
    ]
    files = [read(src / (name + ".jsonl")) for name in names]
    if any(f.keys() != files[0].keys() for f in files[1:]):
        raise ValueError("the five prior decision pools must match")
    keep = set()
    for key in files[0]:
        if key[-1] != "checker" or any(f[key][BASE]["loss"] is None for f in files):
            continue
        board = state(key[0])
        white, black = pip_count(board)
        if not any(board.off) and white - black >= 200:
            keep.add(key[0])
    if len(keep) != 21:
        raise ValueError("expected the 21 previously graded extreme boards")
    for phase in ("a", "d"):
        (dest / phase / "refs").mkdir(parents=True, exist_ok=False)
    manifest = json.loads((prior / "split.json").read_text())
    manifest["files"] = {}
    counts = {"a": 0, "d": 0}
    for ref in sorted((src / "refs").glob("*.jsonl")):
        analysis = dest / "a/refs" / ref.name
        with analysis.open("x") as out:
            for line in ref.read_text().splitlines():
                if tuple(json.loads(line)["board"]) in keep:
                    print(line, file=out)
        reserve = dest / "d/refs" / ref.name
        shutil.copyfile(prior / "a/refs" / ref.name, reserve)
        for phase, path in [("a", analysis), ("d", reserve)]:
            n = len(path.read_text().splitlines())
            counts[phase] += n
            manifest["files"][str(path.relative_to(dest))] = {
                "count": n,
                "sha256": digest(path),
            }
    if counts != {"a": 21, "d": 700}:
        raise ValueError("unexpected analysis or reserve size")
    shutil.copyfile(prior / "blocked.bin", dest / "blocked.bin")
    with (dest / "split.json").open("x") as f:
        json.dump(manifest, f, indent=2)
    load_blocked(dest)
    return counts


def summarize(rows, original):
    """Compare on common grades only. A deeper search can choose ungraded moves."""
    paired = []
    ranks = []
    screened_out = 0
    seen = set()
    n_moves = 0
    for row in rows:
        key = (tuple(row["board"]), tuple(row["dice"]))
        moves = row["candidates"]
        if key in seen or key not in original:
            raise ValueError("duplicate or unknown position")
        seen.add(key)
        n_moves += len(moves)
        (picked,) = [m for m in moves if m["picked"]]
        best = [m for m in moves if m["loss"] == 0]
        if not best or picked["loss"] != original[key] or picked["loss"] is None:
            raise ValueError("missing reference winner or changed baseline")
        if picked["loss"] > 0:
            ranks.append(min(m["rank0"] for m in best))
            screened_out += not any(m["kept"] for m in best)
        if moves[0]["loss"] is not None:
            paired.append((picked["loss"], moves[0]["loss"]))
    if not paired or len(seen) != len(original):
        raise ValueError("incomplete trace")
    return {
        "positions": len(rows),
        "legal_moves": n_moves,
        "misses": len(ranks),
        "misses_outside_top_two": sum(r > 2 for r in ranks),
        "misses_screened_out": screened_out,
        "misses_evaluated": len(ranks) - screened_out,
        "shared_grades": len(paired),
        "base_pr": 500 * sum(a for a, _ in paired) / len(paired),
        "all_roots_pr": 500 * sum(b for _, b in paired) / len(paired),
        "better": sum(a > b for a, b in paired),
        "worse": sum(a < b for a, b in paired),
    }


def diagnose(prior, dest):
    load_blocked(dest)
    prior_scores = read(prior / "d/wide.jsonl")
    original = {
        (k[0], k[3]): prior_scores[k][BASE]["loss"]
        for k in read(dest / "a/wide.jsonl")
        if k[-1] == "checker"
    }
    if len(original) != 21:
        raise ValueError("expected 21 positions in the replay")
    rows = (dest / "a/trace.jsonl").read_text().splitlines()
    return summarize([json.loads(r) for r in rows], original)


def pair_stats(values, target):
    """Triples hold the root, parent's top move and rival, in that order."""
    import numpy as np

    # Both successors are from the opponent's perspective, so smaller is better.
    gap = values[:, 1] - values[:, 2]
    true_gap = target[:, 1] - target[:, 2]
    return {
        "triples": len(gap),
        "value_mae_meq": float(np.mean(np.abs(values - target)) * 1000),
        "gap_mae_meq": float(np.mean(np.abs(gap - true_gap)) * 1000),
        "rollout_prefers_rival": int(np.count_nonzero(true_gap > 0)),
        "model_prefers_rival": int(np.count_nonzero(gap > 0)),
        "both_prefer_rival": int(np.count_nonzero((gap > 0) & (true_gap > 0))),
    }


def pairs(dest):
    """Post-training fit diagnostic on the selected rows, never a strength test."""
    import numpy as np
    import torch

    from model import ProbNetwork, prob5_postprocess, prob5_to_equity
    from tools.grandmaster_contact import bank_data
    from tools.grandmaster_prob5 import DEFAULT

    torch.set_num_threads(1)
    x, y, triples, _ = bank_data(dest, load_blocked(dest), pre_bearoff=True)
    target = prob5_to_equity(torch.from_numpy(y)).numpy()
    allowed = {tuple(t) for t in triples}
    result = {}
    for seed in ("840101", "840102"):
        folder = dest / "c" / seed
        with np.load(folder / "plan.npz") as plan:
            ids = plan["hard_indices"].reshape(-1, 3)
        if len(ids) != 128 or any(tuple(t) not in allowed for t in ids):
            raise ValueError("unexpected training triples")
        result[seed] = {}
        for arm in ("parent", "control", "expert"):
            net = ProbNetwork.load(
                DEFAULT if arm == "parent" else folder / (arm + ".pt")
            )
            with torch.no_grad():
                raw = net(torch.from_numpy(x))
                probs = prob5_postprocess(raw.sigmoid() if net.raw_logits else raw)
                values = prob5_to_equity(probs).numpy()
            result[seed][arm] = pair_stats(values[ids], target[ids])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("prepare", "diagnose", "pairs"):
        command = sub.add_parser(name)
        if name != "pairs":
            command.add_argument("prior", type=Path)
        command.add_argument("dest", type=Path)
    args = vars(parser.parse_args())
    run = {"prepare": prepare, "diagnose": diagnose, "pairs": pairs}[args.pop("action")]
    print(json.dumps(run(**args), indent=2))
