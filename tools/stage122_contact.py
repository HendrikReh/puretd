"""Fit a Stage 12.2 contact or Stage 12.3 priming Prob5 candidate on a sealed development split."""

import argparse
import copy
import hashlib
import json
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from backgammon_engine import BLACK
from encoding import Perspective196Encoder
from export_weights import export_live
from model import ProbNetwork
from tools.grandmaster_contact import board_key, state
from tools.grandmaster_prob5 import DEFAULT
from tools.grandmaster_ranking import equity

SEED = 1226709
# Both arms start from the same parent and see the same shuffled pairs.
ARMS = (("head", 0.00015, 12), ("tail", 0.000012, 8))
BATCH = 256


def schedule(protocol, targets):
    if protocol == "stage12.2" and targets == [1, 8, 10, 13, 14]:
        return SEED, ARMS
    if protocol == "stage12.3" and targets == [10]:
        # A separate, smaller correction to the original parent for a single
        # direction of play. Never initialize from the broad contact trial.
        return 1236719, (("head", 0.00004, 8), ("tail", 0.000005, 6))
    raise ValueError("Unexpected Stage 12 protocol or contact groups")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(board):
    """The input is a NeonGammon afterstate. Black will roll next."""
    pos = state(board)
    pos.turn = BLACK
    return Perspective196Encoder().encode(pos)


def rows(path, expected, split, targets, protected, *, augmented=False, games=None):
    if digest(path) != expected or split not in ("train", "valid"):
        raise ValueError("Invalid development bank")
    if games is None:
        games = range(850, 1100) if split == "valid" else range(1100, 2600)
    seen, keys, origins = set(), set(), {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            g = row["game"]
            eligible = g in games
            boards, labels = row["candidates"], row["eq"]
            root = board_key(row["board"])
            identity = root
            if augmented:
                dice = row["dice"]
                if len(dice) != 2 or not all(type(d) is int and 1 <= d <= 6 for d in dice):
                    raise ValueError("Invalid training dice")
                origin = (g, row["turn"], tuple(row["board"]))
                if origins.setdefault(root, origin) != origin:
                    raise ValueError("Repeated root outside the original turn")
                identity = root, tuple(sorted(dice))
            states = {root, *(board_key(b) for b in boards)}
            if (
                not eligible
                or row["slot"] not in targets
                or identity in seen
                or not states.isdisjoint(protected)
                or len(boards) < 2
                or len(boards) != len(labels)
                or len({tuple(b) for b in boards}) != len(boards)
                or not 0 <= row["parent"] < len(boards)
                or row["parent"] != row["prob5"]
                or not all(-3.000001 <= v <= 3.000001 for v in labels)
            ):
                raise ValueError(f"Invalid or overlapping {split} row in game {g}")
            keys.update(states)
            seen.add(identity)
            yield row
    if not seen:
        raise ValueError(f"Empty {split} split")
    protected.update(keys)


@dataclass
class Bank:
    x: torch.Tensor
    probs: torch.Tensor
    opponent: torch.Tensor
    labels: np.ndarray
    starts: np.ndarray
    parent: np.ndarray
    slots: np.ndarray
    terminals: int


def logits(model, features):
    return model.head(model.trunk[6:](features))


@torch.no_grad()
def cache(model, records):
    """Cache the frozen first three layers, keeping all validation alternatives."""
    arrays, heads, starts, labels, parent, slots = [], [], [], [], [], []
    buf = []
    skipped = 0

    def flush():
        x = torch.from_numpy(np.stack(buf))
        features = model.trunk[:6](x)
        arrays.append(features)
        heads.append(logits(model, features))
        buf.clear()

    for row in records:
        # Exact terminal moves are adjudicated by the Rust engine. They do
        # not provide a target for this neural contact correction.
        if any(not any(v > 0 for v in b[1:]) for b in row["candidates"]):
            skipped += 1
            continue
        starts.append(len(labels))
        parent.append(len(labels) + row["parent"])
        slots.append(row["slot"])
        labels.extend(row["eq"])
        for b in row["candidates"]:
            buf.append(encode(b))
            if len(buf) == 4096:
                flush()
    if buf:
        flush()
    if not arrays:
        raise ValueError("No nonterminal development rows")
    values = torch.cat(heads)
    return Bank(
        torch.cat(arrays),
        values.sigmoid(),
        equity(values),
        np.array(labels),
        np.array(starts),
        np.array(parent),
        np.array(slots),
        skipped,
    )


def pairs(bank):
    """Correct a missed best play, or protect it against the parent's closest rival."""
    rivals, targets, weights = [], [], []
    for i, (start, end) in enumerate(
        zip(bank.starts, [*bank.starts[1:], len(bank.labels)], strict=True)
    ):
        gold = start + int(bank.labels[start:end].argmax())
        rival = bank.parent[i]
        if rival == gold:
            values = bank.opponent[start:end].clone()
            values[gold - start] = torch.inf
            rival = start + int(values.argmin())
        gap = bank.labels[gold] - bank.labels[rival]
        loss = bank.labels[gold] - bank.labels[bank.parent[i]]
        rivals.append([gold, rival])
        targets.append(gap)
        weights.append(3.0 if loss >= 0.020 else 1.5 if loss >= 0.005 else 1.0)
    return (
        torch.tensor(rivals),
        torch.tensor(targets, dtype=torch.float32),
        torch.tensor(weights),
    )


def objective(raw, prior, gap, weights):
    # A lower opponent equity wins. Limit pressure to exaggerate already clear
    # gaps and penalize drift of all five probabilities, including gammons.
    predicted = equity(raw)
    margin = predicted[:, 1] - predicted[:, 0]
    target = gap.clamp_max(0.080)
    margin = torch.where(gap > 0.080, margin.clamp_max(0.080), margin)
    ranking = F.smooth_l1_loss(margin, target, beta=0.015, reduction="none")
    return (weights * ranking).mean() + 40 * F.mse_loss(raw.sigmoid(), prior)


def choose(bank, opponent):
    ends = [*bank.starts[1:], len(bank.labels)]
    return np.array([s + opponent[s:e].argmin() for s, e in zip(bank.starts, ends, strict=True)])


def metrics(bank, picks):
    best = np.maximum.reduceat(bank.labels, bank.starts)
    loss = best - bank.labels[picks]
    return {
        "decisions": len(picks),
        "pr": float(500 * loss.mean()),
        "errors": int((loss >= 0.020).sum()),
        "blunders": int((loss >= 0.080).sum()),
        "changed": int((picks != bank.parent).sum()),
    }


@torch.no_grad()
def validate(model, bank):
    raw = torch.cat([logits(model, x) for x in bank.x.split(4096)])
    picks = choose(bank, equity(raw).numpy())
    return dict(
        **metrics(bank, picks),
        probability_rmse=float(F.mse_loss(raw.sigmoid(), bank.probs).sqrt()),
    )


def train(parent, train_bank, valid_bank, *, seed=SEED, arms=None):
    ids, gaps, weights = pairs(train_bank)
    best = None
    curve = []
    for arm, lr, epochs in ARMS if arms is None else arms:
        model = copy.deepcopy(parent)
        model.requires_grad_(False)
        model.head.requires_grad_(True)
        if arm == "tail":
            model.trunk[6:].requires_grad_(True)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0)
        rng = torch.Generator().manual_seed(seed)
        for epoch in range(1, epochs + 1):
            for batch in torch.randperm(len(ids), generator=rng).split(BATCH):
                idx = ids[batch]
                raw = logits(model, train_bank.x[idx])
                loss = objective(raw, train_bank.probs[idx], gaps[batch], weights[batch])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
            stats = dict(arm=arm, epoch=epoch, lr=lr, **validate(model, valid_bank))
            curve.append(stats)
            print(
                arm,
                epoch,
                round(stats["pr"], 6),
                stats["errors"],
                stats["changed"],
                flush=True,
            )
            rank = (stats["pr"], stats["probability_rmse"])
            if best is None or rank < best[0]:
                best = (rank, copy.deepcopy(model), stats)
    return best[1], best[2], curve


def run(dev, out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(3)
    version = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    spec = dev / "training.json"
    cfg = json.loads(spec.read_bytes())
    seed, arms = schedule(cfg["protocol"], cfg["targets"])
    torch.manual_seed(seed)
    parent = ProbNetwork.load(DEFAULT).eval()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        base = Path(tmp) / "parent.bin"
        export_live(parent, str(base))
        if digest(base) != cfg["parent"] or parent.hidden_sizes != [
            768,
            768,
            512,
            256,
            256,
        ]:
            raise ValueError("Parent differs from the benchmark")
        protected = set()

        def load(name):
            bank = cache(
                parent,
                rows(
                    dev / f"{name}.jsonl",
                    cfg[name],
                    name,
                    cfg["targets"],
                    protected,
                    augmented=cfg["protocol"] == "stage12.3",
                ),
            )
            print(
                name,
                len(bank.parent),
                len(bank.labels),
                "terminal skips",
                bank.terminals,
                flush=True,
            )
            return bank

        valid = load("valid")
        training = load("train")
        baseline = metrics(valid, valid.parent)
        parity = validate(parent, valid)
        if parity["changed"] > max(1, len(valid.parent) // 1000):
            raise ValueError("Check next-roller perspective and parent parity")
        print("Parent", baseline, "Python parity", parity, flush=True)
        selected, stats, curve = train(parent, training, valid, seed=seed, arms=arms)
        dest = Path(tmp) / "results"
        dest.mkdir()
        pt, binary = dest / "selected.pt", dest / "selected.bin"
        selected.save(str(pt), train_params=dict(protocol=cfg["protocol"], seed=seed, **stats))
        export_live(ProbNetwork.load(str(pt)), str(binary))
        summary = {
            "protocol": cfg["protocol"],
            "targets": cfg["targets"],
            "seed": seed,
            "batch": BATCH,
            "revision": version,
            "python": sys.version.split()[0],
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "threads": torch.get_num_threads(),
            "arms": arms,
            "trainer": digest(Path(__file__)),
            "development": digest(spec),
            "parent": cfg["parent"],
            "parent_pt": digest(DEFAULT),
            "checkpoint": digest(pt),
            "export": digest(binary),
            "selected": stats,
            "validation_improved": stats["pr"] < baseline["pr"],
            "baseline": baseline,
            "validation_parity": parity,
            "curve": curve,
            "slots": dict(Counter(training.slots.tolist())),
            "train_alternatives": len(training.labels),
            "validation_alternatives": len(valid.labels),
            "train_parent": metrics(training, training.parent),
            "train_fit": validate(selected, training),
            "terminal_skips": {"valid": valid.terminals, "train": training.terminals},
        }
        (dest / "fit.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        dest.rename(out)
    print("Selected by validation", stats, "export", summary["export"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.development, args.output)
