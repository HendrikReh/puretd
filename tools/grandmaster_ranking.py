"""Matched BCE vs BCE plus pairwise ranking on pre-bearoff successors."""

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model import ProbNetwork, prob5_to_equity
from tools import grandmaster_contact as gc
from tools.grandmaster_prob5 import DEFAULT, check_rows

MIN_GAP = 0.05
TEMPERATURE = 0.06
STEPS = 400
LR = 1e-5
RANK_WEIGHT = 0.002
SEEDS = (840201, 840202)


def equity(logits):
    """Match prob5_postprocess without in-place changes to autograd inputs."""
    w, wg, wb, lg, lb = logits.sigmoid().unbind(-1)
    wg = torch.minimum(wg, w)
    lg = torch.minimum(lg, 1 - w)
    return prob5_to_equity(
        torch.stack((w, wg, wb.minimum(wg), lg, lb.minimum(lg)), dim=-1)
    )


def rank_loss(values, targets, rival_weight=1.0):
    """Rows are pairs of opponent equities. Positive gap means prefer the rival."""
    gap = values[:, 0] - values[:, 1]
    reference = targets[:, 0] - targets[:, 1]
    keep = reference.abs() >= MIN_GAP
    term = F.softplus(-reference.sign() * gap / TEMPERATURE)
    term = torch.where(reference > 0, rival_weight * term, term)
    return (term * keep).sum() / keep.sum().clamp_min(1)


def regrets(pred, targets):
    """Equity lost to the better rollout option. Keep the first move on ties."""
    gap = targets[:, 0] - targets[:, 1]
    return torch.where(pred[:, 1] < pred[:, 0], -gap, gap).clamp_min(0)


def paired_gain(control, candidate, targets):
    """Resample whole validation pairs. Positive mEq favors the candidate."""
    delta = (regrets(control, targets) - regrets(candidate, targets)).numpy() * 1000
    idx = np.random.default_rng(20261215).integers(len(delta), size=(10000, len(delta)))
    return {
        "gain_meq": float(delta.mean()),
        "ci95_meq": np.quantile(delta[idx].mean(axis=1), [0.025, 0.975]).tolist(),
        "better": int((delta > 0).sum()),
        "worse": int((delta < 0).sum()),
    }


def metrics(pred, targets):
    gap = targets[:, 0] - targets[:, 1]
    rival = pred[:, 1] < pred[:, 0]
    clear = gap.abs() >= MIN_GAP
    regret = regrets(pred, targets)
    return {
        "pairs": len(gap),
        "clear": int(clear.sum()),
        "clear_errors": int((clear & (rival != (gap > 0))).sum()),
        "correct_reversals": int((clear & rival & (gap > 0)).sum()),
        "wrong_reversals": int((clear & rival & (gap < 0)).sum()),
        "rollout_reversals": int((clear & (gap > 0)).sum()),
        "picked_rival": int(rival.sum()),
        "mean_regret_meq": float(regret.mean() * 1000),
        "value_mae_meq": float((pred - targets).abs().mean() * 1000),
    }


def pairs(data, triples):
    x, y = data
    return torch.from_numpy(x[triples[:, 1:]]), torch.from_numpy(y[triples[:, 1:]])


def training_data(prior):
    path = prior / "b/hard.npz"
    audit = json.loads((prior / "b/audit.json").read_text())
    if gc.digest(path) != audit["bank_sha256"]:
        raise ValueError("training bank changed after audit")
    blocked = gc.load_blocked(prior)
    x, y, triples, meta = gc.bank_data(prior, blocked, pre_bearoff=True)
    gc.pre_bearoff_groups(x, triples, meta)
    if len(triples) != 160:
        raise ValueError("expected 160 distinct training triples")
    blocked.update(gc.feature_key(row) for row in x)
    return pairs((x, y), triples), blocked


def validation_data(path, blocked):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["meta"].item())
        x, y, tags = data["x"], data["tgt"], data["tag"]
    check_rows(x, y)
    if (
        meta["partial"]
        or meta["seed"] != 840200
        or meta.get("pre_bearoff") != "single-runner-170-200-v1"
        or meta["rollout"]["trials"] != 324
        or meta["rollout"]["truncate_plies"] != 32
        or meta["rollout"]["vr_plies"] != 8
        or meta["mode"] != "prob5"
    ):
        raise ValueError("wrong validation bank configuration")
    triples = gc.clean_triples(x, tags, blocked)
    if len(triples) != 80 or len(x) != 240:
        raise ValueError("validation overlap, duplicate or wrong sample size")
    gaps = gc.pip_deficits(x[triples[:, 0]])
    if (gaps < 170).any() or (gaps >= 200).sum() != 40 or np.any(x[:, [97, 195]]):
        raise ValueError("invalid validation bands")
    return pairs((x, y), triples)


def select(prior, out):
    """Reuse the previous reserve solely for descriptive 2-ply analysis."""
    gc.load_blocked(prior)
    dest = out / "search/refs"
    dest.mkdir(parents=True, exist_ok=False)
    seen = set()
    for source in sorted((prior / "d/refs").glob("*.jsonl")):
        with (dest / source.name).open("x") as f:
            for line in source.read_text().splitlines():
                row = json.loads(line)
                if row["kind"] != "checker":
                    continue
                pos = gc.state(row["board"])
                white, black = gc.pip_count(pos)
                if not any(pos.off) and white - black >= 170:
                    key = gc.board_key(row["board"])
                    if key in seen:
                        raise ValueError("duplicate board in previous reserve")
                    seen.add(key)
                    print(line, file=f)
    if len(seen) != 68:
        raise ValueError("unexpected previous reserve")


def anchors(parent, blocked, seed):
    from puretd.training.mlx_trainer import get_weights_memory
    from puretd.training.threaded_collect import ThreadedCollector
    from trainer import DEFAULT_MAX_EPISODE_PLIES

    collector = ThreadedCollector(6, "neon")
    try:
        job = collector.submit_round(
            get_weights_memory(parent),
            800,
            random.Random(seed),
            oneply=False,
            jacoby=False,
            max_plies=DEFAULT_MAX_EPISODE_PLIES,
            use_arena=True,
            chunk_eps=4,
            shared_counter=False,
        )
        x, _, dropped, _ = job.get_assembled()
        if dropped or x is None:
            raise RuntimeError("incomplete anchor collection")
        x = x.copy()
    finally:
        collector.close()
    clean = [i for i, row in enumerate(x) if gc.feature_key(row) not in blocked]
    return torch.from_numpy(x[clean])


@torch.no_grad()
def logits(net, x):
    return torch.cat([net.head(net.trunk(batch)) for batch in x.split(1024)])


def fit(prior, out):
    from tools.export_bgnv_stdlib import export_pt_to_bgnv
    from trainer import _atomic_torch_save, snapshot_model_payload

    (x, y), blocked = training_data(prior)
    target = prob5_to_equity(y)
    parent = ProbNetwork.load(DEFAULT)
    gap = target[:, 0] - target[:, 1]
    # Global counts keep the training weight stable even in homogeneous minibatches.
    ratio = int((gap <= -MIN_GAP).sum()) / max(1, int((gap >= MIN_GAP).sum()))
    dest = out / "fit"
    dest.mkdir(parents=True, exist_ok=False)
    for seed in SEEDS:
        folder = dest / str(seed)
        folder.mkdir()
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        pool = anchors(parent, blocked, seed)
        anchor_logits = logits(parent, pool)
        anchor_y = anchor_logits.sigmoid()
        anchor_ids = torch.from_numpy(rng.integers(len(pool), size=(STEPS, 224)))
        ids = torch.from_numpy(
            np.concatenate(
                [rng.permutation(len(x)) for _ in range(STEPS // 10)]
            ).reshape(STEPS, 16)
        )
        np.savez(
            folder / "plan.npz",
            pairs=ids.numpy(),
            anchors=anchor_ids.numpy(),
            features=pool.numpy(),
        )
        cfg = {
            "seed": seed,
            "steps": STEPS,
            "lr": LR,
            "temperature": TEMPERATURE,
            "min_gap": MIN_GAP,
            "parent_sha256": gc.digest(DEFAULT),
            "bank_sha256": gc.digest(prior / "b/hard.npz"),
            "plan_sha256": gc.digest(folder / "plan.npz"),
        }
        result = {"config": cfg}
        for arm, weight, multiplier in (
            ("bce", 0.0, 1.0),
            ("rank", RANK_WEIGHT, 1.0),
            ("balanced", RANK_WEIGHT, ratio),
        ):
            net = copy.deepcopy(parent)
            opt = torch.optim.Adam(net.parameters(), lr=LR)
            for batch, idx in zip(ids, anchor_ids):
                inputs = torch.cat((x[batch].flatten(0, 1), pool[idx]))
                labels = torch.cat((y[batch].flatten(0, 1), anchor_y[idx]))
                raw = net.head(net.trunk(inputs))
                loss = F.binary_cross_entropy_with_logits(raw, labels)
                if weight:
                    loss = loss + weight * rank_loss(
                        equity(raw[:32]).view(-1, 2), target[batch], multiplier
                    )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
            pred = equity(logits(net, x.flatten(0, 1))).view(-1, 2)
            drift = (
                (equity(logits(net, pool[:4096])) - equity(anchor_logits[:4096]))
                .abs()
                .mean()
            )
            path = folder / (arm + ".pt")
            if not torch.isfinite(pred).all() or not torch.isfinite(drift):
                raise ValueError("nonfinite predictions")
            _atomic_torch_save(
                str(path),
                snapshot_model_payload(
                    net, dict(cfg, rank_weight=weight, rival_weight=multiplier)
                ),
            )
            export_pt_to_bgnv(path, path.with_suffix(".bin"))
            result[arm] = {
                "train": metrics(pred, target),
                "anchor_drift_meq": float(1000 * drift),
                "sha256": gc.digest(path),
            }
            print(seed, arm, result[arm], flush=True)
        (folder / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


def evaluate(prior, out):
    _, blocked = training_data(prior)
    models = {"parent": DEFAULT}
    for seed in SEEDS:
        folder = out / "fit" / str(seed)
        record = json.loads((folder / "metrics.json").read_text())
        if (
            record["config"]["parent_sha256"] != gc.digest(DEFAULT)
            or record["config"]["bank_sha256"] != gc.digest(prior / "b/hard.npz")
            or record["config"]["plan_sha256"] != gc.digest(folder / "plan.npz")
        ):
            raise ValueError("changed model inputs")
        with np.load(folder / "plan.npz") as plan:
            blocked.update(gc.feature_key(row) for row in plan["features"])
        for arm in ("bce", "rank", "balanced"):
            path = folder / (arm + ".pt")
            if record[arm]["sha256"] != gc.digest(path):
                raise ValueError("changed checkpoint")
            models[f"{seed}-{arm}"] = path
    path = out / "validation/new.npz"
    x, y = validation_data(path, blocked)
    target = prob5_to_equity(y)
    report = {"validation_sha256": gc.digest(path), "models": {}}
    predictions = {}
    for name, p in models.items():
        pred = equity(logits(ProbNetwork.load(p), x.flatten(0, 1))).view(-1, 2)
        if not torch.isfinite(pred).all():
            raise ValueError(f"nonfinite prediction for {name}")
        predictions[name] = pred
        report["models"][name] = metrics(pred, target)
    report["vs_bce"] = {
        f"{seed}-{arm}": paired_gain(
            predictions[f"{seed}-bce"], predictions[f"{seed}-{arm}"], target
        )
        for seed in SEEDS
        for arm in ("rank", "balanced")
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "evaluate", "select"))
    parser.add_argument("prior", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    {"fit": fit, "evaluate": evaluate, "select": select}[args.action](
        args.prior, args.out
    )
