"""Stage 12.4. Distil expert move lists into the tail of 5L-Wide Prob5 on Metal."""

import argparse
import copy
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from puretd.training import mlx_trainer as mlx
from tools import stage122_contact as fit

SEEDS = [1246709, 1246719, 1246729]
GAMES = {"valid": range(2900, 3300), "train": range(3300, 5300)}
SLOTS = list(range(1, 17))
WIDTH = 4
TEMPERATURE = 0.020
LR = 0.000004
EPOCHS = 4


def targets(row):
    """Check perspective before blending any training-only rollout into the ranking."""
    eq = np.array(row["eq"], dtype=np.float64)
    teacher = np.asarray(row["teacher"], dtype=np.float64)
    if not 2 <= len(eq) <= WIDTH or teacher.shape != (len(eq), 5) or eq[0] != eq.max():
        raise ValueError("Invalid expert shortlist")
    w, wg, wb, lg, lb = teacher.T
    if (
        not np.isfinite(teacher).all()
        or np.any(teacher < 0)
        or np.any(teacher > 1)
        or np.any((wb > wg) | (wg > w) | (lb > lg) | (lg > 1 - w + 1e-6))
        or not np.allclose(eq, 1 - 2 * w - wg - wb + lg + lb, atol=1e-6, rtol=0)
    ):
        raise ValueError("Invalid next-roller expert scores")
    loss = eq[0] - eq[row["parent"]]
    if "rollout" in row:
        scores = np.asarray(row["rollout"], dtype=np.float64)
        if (
            scores.shape != (len(eq), 2)
            or not np.isfinite(scores).all()
            or np.any((scores[:, 1] < 0) | (scores[:, 1] >= 1))
            or not 0.005 <= loss < 0.080
        ):
            raise ValueError("Unexpected rollout")
        # A noisy rollout can refine a close decision by at most 5 mEq per play.
        eq += 0.2 * (scores[:, 0] - eq).clip(-0.025, 0.025)
    weight = 2.0 if 0.020 <= loss < 0.080 else 1.5 if 0.005 <= loss < 0.020 else 1.0
    return teacher, eq, weight


def training_bank(parent, records):
    labels = []

    def eligible():
        for row in records:
            if any(not any(n > 0 for n in b[1:]) for b in row["candidates"]):
                continue
            labels.append(targets(row))
            yield row

    bank = fit.cache(parent, eligible())
    n = len(labels)
    ids = np.zeros((n, WIDTH), dtype=np.int32)
    teacher = np.zeros((n, WIDTH, 5), dtype=np.float32)
    score = np.zeros((n, WIDTH), dtype=np.float32)
    mask = np.zeros((n, WIDTH), dtype=bool)
    weights = np.zeros(n, dtype=np.float32)
    for i, ((p, eq, weight), start) in enumerate(zip(labels, bank.starts, strict=True)):
        stop = len(eq)
        ids[i, :stop] = np.arange(start, start + stop)
        teacher[i, :stop] = p
        score[i, :stop] = eq
        mask[i, :stop] = True
        weights[i] = weight
    return bank, (ids, teacher, score, mask, weights)


def objective(mx, nn, raw, prior, teacher, score, mask, weights, *, rank_target=None):
    # The five outputs describe the opponent on roll. Negate the opponent's
    # equity for the move distribution. Padded plays do not enter either loss.
    p = mx.sigmoid(raw)
    nested = mlx._prob5_postprocess_mx(mx, p.reshape(-1, 5)).reshape(raw.shape)
    mover = 1 - mx.sum(nested * mx.array([2.0, 1.0, 1.0, -1.0, -1.0]), axis=-1)
    target = rank_target
    if target is None:
        target = mx.softmax(mx.where(mask, score / TEMPERATURE, -1e6), axis=-1)
    logp = nn.log_softmax(mx.where(mask, mover / TEMPERATURE, -1e6), axis=-1)
    ranking = -TEMPERATURE * mx.sum(target * logp, axis=-1)
    bce = mlx._bce_with_logits_mx(mx, nn, raw, teacher)
    calibration = mx.mean(0.5 * bce + 40 * mx.square(p - prior), axis=-1)
    per_decision = mx.sum(mx.where(mask, calibration, 0), axis=-1) / mx.sum(mask, axis=-1)
    return mx.mean(weights * ranking + per_decision)


def train(parent, training, validation, seed, epochs=EPOCHS):
    mx, nn, optim = mlx._import_mlx()
    mx.random.seed(seed)
    bank, arrays = training
    model = copy.deepcopy(parent)
    layers = mlx._torch_prob5_layers(model)[3:]
    tail = mlx._build_mlp_module(mx, nn, [*model.hidden_sizes[2:], 5], model.activation, False)
    mlx._copy_torch_layers_to_mlx(mx, layers, tail.layers)
    optimizer = optim.Adam(learning_rate=LR, bias_correction=True)
    optimizer.init(tail.trainable_parameters())
    state = [tail.state, optimizer.state]
    features, prior = mx.array(bank.x.numpy()), mx.array(bank.probs.numpy())
    ids, teacher, score, mask, weights = map(mx.array, arrays)
    mx.eval(state, features, prior, ids, teacher, score, mask, weights)

    def loss(net, batch):
        idx = ids[batch]
        raw = net(features[idx])
        return objective(
            mx, nn, raw, prior[idx], teacher[batch], score[batch], mask[batch], weights[batch]
        )

    value_and_grad = nn.value_and_grad(tail, loss)

    def update(batch):
        value, grads = value_and_grad(tail, batch)
        grads, _ = optim.clip_grad_norm(grads, 1.0)
        optimizer.update(tail, grads)
        return value

    step = mx.compile(update, inputs=state, outputs=state)
    rng = np.random.default_rng(seed)
    size = len(bank.starts)
    for epoch in range(1, epochs + 1):
        order = rng.permutation(size).astype(np.int32)
        losses = []
        for i in range(0, size, fit.BATCH):
            losses.append(step(mx.array(order[i : i + fit.BATCH])))
            if len(losses) % 32 == 0:
                mx.async_eval(state)
        mean = float(mx.mean(mx.stack(losses)).item())
        if not math.isfinite(mean):
            raise ValueError("Nonfinite MLX update")
        mlx._copy_mlx_layers_to_torch(mx, tail.layers, layers)
        stats = dict(seed=seed, epoch=epoch, loss=mean, **fit.validate(model, validation))
        print(stats, flush=True)
        yield model, stats


def run(dev, dest):
    if dest.exists():
        raise FileExistsError(dest)
    spec = dev / "training.json"
    cfg = json.loads(spec.read_bytes())
    if (cfg["protocol"], cfg["seeds"], cfg["targets"], cfg["reviewed"]) != (
        "stage12.4",
        SEEDS,
        SLOTS,
        256,
    ):
        raise ValueError("Wrong distillation protocol")
    torch.set_num_threads(3)
    parent = fit.ProbNetwork.load(fit.DEFAULT).eval()
    protected = set()

    def records(name):
        return fit.rows(dev / f"{name}.jsonl", cfg[name], name, SLOTS, protected, games=GAMES[name])

    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        base = Path(tmp) / "parent.bin"
        fit.export_live(parent, str(base))
        if fit.digest(base) != cfg["parent"] or parent.hidden_sizes != [768, 768, 512, 256, 256]:
            raise ValueError("Unexpected parent")
        validation = fit.cache(parent, records("valid"))
        baseline = fit.metrics(validation, validation.parent)
        parity = fit.validate(parent, validation)
        if len(validation.starts) < 5000 or parity["changed"] > len(validation.starts) // 1000:
            raise ValueError("Check validation coverage and parent parity")
        reviewed = set()

        def training_rows():
            for r in records("train"):
                if "rollout" in r:
                    reviewed.add(r["rollout_seed"])
                yield r

        training = training_bank(parent, training_rows())
        bank = training[0]
        if (
            len(bank.starts) < 50000
            or len(bank.starts) != cfg["decisions"]
            or reviewed != {12480000 + 1000 * i for i in range(cfg["reviewed"])}
        ):
            raise ValueError("Incomplete expert bank")
        print("Parent", baseline, "parity", parity, flush=True)
        curve = []
        best = None
        for seed in SEEDS:
            for model, stats in train(parent, training, validation, seed):
                curve.append(stats)
                rank = (stats["pr"], stats["probability_rmse"])
                if best is None or rank < best[0]:
                    best = rank, copy.deepcopy(model), stats
        _, selected, stats = best
        out = Path(tmp) / "fit"
        out.mkdir()
        pt, binary = out / "selected.pt", out / "selected.bin"
        selected.save(str(pt), train_params=dict(protocol=cfg["protocol"], **stats))
        fit.export_live(fit.ProbNetwork.load(str(pt)), str(binary))
        summary = {
            "protocol": cfg["protocol"],
            "targets": SLOTS,
            "seeds": SEEDS,
            "development": fit.digest(spec),
            "parent": cfg["parent"],
            "parent_pt": fit.digest(fit.DEFAULT),
            "checkpoint": fit.digest(pt),
            "export": fit.digest(binary),
            "selected": stats,
            "curve": curve,
            "validation_improved": stats["pr"] < baseline["pr"],
            "baseline": baseline,
            "validation_parity": parity,
            "train_parent": fit.metrics(bank, bank.parent),
            "train_fit": fit.validate(selected, bank),
            "train_alternatives": len(bank.labels),
            "valid_alternatives": len(validation.labels),
            "trainer": fit.digest(Path(__file__)),
            "cache": fit.digest(Path(fit.__file__)),
            "revision": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=fit.ROOT, text=True
            ).strip(),
            "backend": "MLX",
            "lr": LR,
            "batch": fit.BATCH,
            "temperature": TEMPERATURE,
        }
        (out / "fit.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        out.rename(dest)
        print("Selected", stats, summary["export"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.development, args.output)
