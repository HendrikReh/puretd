"""Train a two-category repair starting with the sealed Stage 12.4 contact network."""

import argparse
import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import stage122_contact as fit
from tools import stage124_distill as d

SLOTS = [1, 11]
SEEDS = [1256709, 1256719, 1256729]
EPOCHS = 6
REVIEWS = 320


def validate_spec(cfg, parent, dev):
    spec = json.loads((parent / "fit.json").read_bytes())
    if (
        cfg["protocol"] != "stage12.5"
        or cfg["targets"] != SLOTS
        or cfg["reviewed"] != REVIEWS
        or spec["protocol"] != "stage12.4"
        or not spec["validation_improved"]
        or cfg["previous"] != fit.digest(parent / "fit.json")
        or cfg["checkpoint"] != spec["checkpoint"]
        or cfg["parent"] != spec["export"]
        or cfg["checkpoint"] != fit.digest(parent / "selected.pt")
        or cfg["parent"] != fit.digest(parent / "selected.bin")
        or cfg["valid"] != fit.digest(dev / "valid.jsonl")
        or cfg["train"] != fit.digest(dev / "train.jsonl")
    ):
        raise ValueError("Invalid Stage 12.4 initialization or development bank")
    rules = cfg["rollouts"]["config"]
    if (
        rules["n_trials"],
        rules["truncation_depth"],
        rules["decision_ply"],
        rules["enable_vr"],
        rules["cubeful_trial_moves"],
    ) != (648, 10, 1, True, False):
        raise ValueError("Unexpected rollout settings")


def reviewed(rows):
    seeds = set()
    for r in rows:
        if "rollout" in r:
            seed = r["rollout_seed"]
            if seed in seeds:
                raise ValueError("Reused review seed")
            seeds.add(seed)
        yield r
    if seeds != {12580000 + 1000 * i for i in range(REVIEWS)}:
        raise ValueError("Incomplete review")


def fit_candidate(parent, development):
    # The optimizer, masks, calibration anchor and bounded review weights are shared
    # with Stage 12.4. Every shuffle starts from the same immutable checkpoint.
    training, valid = development
    best = None
    curve = []
    for seed in SEEDS:
        for model, stats in d.train(parent, training, valid, seed, epochs=EPOCHS):
            curve.append(stats)
            rank = (stats["pr"], stats["probability_rmse"])
            if best is None or rank < best[0]:
                best = rank, copy.deepcopy(model), stats
    return best[1], best[2], curve


def run(dev, parent, out):
    if out.exists():
        raise FileExistsError(out)
    spec = dev / "training.json"
    cfg = json.loads(spec.read_bytes())
    validate_spec(cfg, parent, dev)
    torch.set_num_threads(3)
    model = fit.ProbNetwork.load(str(parent / "selected.pt")).eval()
    protected = set()

    def rows(name):
        return fit.rows(
            dev / f"{name}.jsonl", cfg[name], name, SLOTS, protected, games=d.GAMES[name]
        )

    valid = fit.cache(model, rows("valid"))
    training = d.training_bank(model, reviewed(rows("train")))
    if any(set(bank.slots) != set(SLOTS) or bank.terminals for bank in (valid, training[0])):
        raise ValueError("Incomplete repair groups")
    baseline = fit.metrics(valid, valid.parent)
    parity = fit.validate(model, valid)
    if parity["changed"] > len(valid.starts) // 1000 or abs(parity["pr"] - baseline["pr"]) > 1e-6:
        raise ValueError("Check parent parity")
    selected, stats, curve = fit_candidate(model, (training, valid))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp) / "checkpoint"
        folder.mkdir()
        pt, binary = folder / "selected.pt", folder / "selected.bin"
        selected.save(str(pt), train_params=dict(protocol=cfg["protocol"], **stats))
        fit.export_live(fit.ProbNetwork.load(str(pt)), str(binary))
        summary = {
            "protocol": cfg["protocol"],
            "targets": SLOTS,
            "previous": cfg["previous"],
            "parent": cfg["parent"],
            "development": fit.digest(spec),
            "checkpoint": fit.digest(pt),
            "export": fit.digest(binary),
            "baseline": baseline,
            "parity": parity,
            "selected": stats,
            "curve": curve,
            "train_baseline": fit.metrics(training[0], training[0].parent),
            "train_fit": fit.validate(selected, training[0]),
            "train_alternatives": len(training[0].labels),
            "valid_alternatives": len(valid.labels),
            "seeds": SEEDS,
            "epochs": EPOCHS,
            "revision": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=fit.ROOT, text=True
            ).strip(),
            "trainer": fit.digest(Path(__file__)),
            "distill": fit.digest(Path(d.__file__)),
            "cache": fit.digest(Path(fit.__file__)),
        }
        (folder / "fit.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        folder.rename(out)
    print("Selected", baseline, stats, summary["export"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dev", "parent", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    run(args.dev, args.parent, args.output)
