"""MLX paired training and native validation for the suite contact experiments."""

import copy
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import suite_contact as study
import torch
from suite_fit_data import rows
from suite_labels import write_json

sys.path.insert(0, str(study.ROOT))
try:
    from tools import stage124_distill as distill
finally:
    sys.path.pop(0)

fit, mlx = distill.fit, distill.mlx
FIT = study.FIT
LIMITS = study.PLAN["limits"]


def schedule():
    arms = FIT["arms"]
    for i, seed in enumerate(sorted(map(int, FIT["shuffle_sha256"]))):
        for arm in arms[::-1] if i % 2 else arms:
            yield arm, seed


def shuffles(seed, size, expected_sha=None):
    permutations = list(study.orders(seed, size))
    digest = hashlib.sha256(b"".join(x.tobytes() for x in permutations)).hexdigest()
    if expected_sha is None:
        expected_sha = FIT["shuffle_sha256"][str(seed)]
    if digest != expected_sha:
        raise ValueError(f"Incorrect batch order for seed {seed}")
    return permutations


def training_bank(parent, records, *, limits=None, arms=None):
    if limits is None:
        limits = LIMITS
    bank = fit.cache(parent, records)
    if (
        bank.terminals
        or len(bank.labels) != limits["train_shortlist_plays"]
        or len(bank.starts) != limits["trainable_decisions"]
    ):
        raise ValueError("Missing or terminal training plays")
    shape = (len(records), FIT["shortlist"])
    ids = np.zeros(shape, dtype=np.int32)
    teacher = np.zeros((*shape, 5), dtype=np.float32)
    scores = np.zeros(shape, dtype=np.float32)
    mask = np.zeros(shape, dtype=bool)
    if arms is None:
        arms = FIT["arms"]
    weights = {name: np.empty(len(records), np.float32) for name in arms}
    for i, (start, row) in enumerate(zip(bank.starts, records, strict=True)):
        n = len(row["eq"])
        if not 2 <= n <= shape[1] or "rollout" in row:
            raise ValueError("Invalid training targets")
        ids[i, :n] = np.arange(start, start + n)
        teacher[i, :n] = row["teacher"]
        scores[i, :n] = row["eq"]
        mask[i, :n] = True
        for arm, values in weights.items():
            values[i] = row["weights"][arm]
    from training_audit import check_targets, check_weights
    if not np.isfinite(bank.x.numpy()).all():
        raise ValueError("Non-finite suite encodings")
    check_targets(teacher[mask], "prob5", mover_equity=scores[mask])
    for arm, values in weights.items():
        check_weights(values, arm)
    return (bank.x.numpy(), bank.probs.numpy(), ids, teacher, scores, mask), weights


def epochs(
    parent, arrays, weights, seed, deadline, *, shuffle_sha=None, rank_target=None
):
    """Reset all mutable state. Reuse only the read-only cache and the objective."""
    mx, nn, optim = mlx._import_mlx()
    mx.set_default_device(mx.gpu)
    mx.random.seed(seed)
    model = copy.deepcopy(parent)
    layers = mlx._torch_prob5_layers(model)[FIT["frozen_hidden_layers"] :]
    tail = mlx._build_mlp_module(
        mx, nn, [*model.hidden_sizes[2:], 5], model.activation, False
    )
    mlx._copy_torch_layers_to_mlx(mx, layers, tail.layers)
    optimizer = optim.Adam(
        learning_rate=FIT["learning_rate"], bias_correction=FIT["bias_correction"]
    )
    optimizer.init(tail.trainable_parameters())
    state = [tail.state, optimizer.state]
    features, prior, ids, teacher, scores, mask, rank_weights = map(
        mx.array, (*arrays, weights)
    )
    if rank_target is not None:
        if (
            rank_target.shape != arrays[-1].shape
            or not np.isfinite(rank_target).all()
            or np.any(rank_target < 0)
            or np.any(rank_target[~arrays[-1]] != 0)
            or not np.allclose(rank_target.sum(axis=1), 1, atol=1e-12, rtol=0)
            or not np.all(weights == 1)
        ):
            raise ValueError("Invalid frozen ranking targets or weights")
        rank_target = mx.array(rank_target.astype(np.float32))
        mx.eval(rank_target)
    mx.eval(state, features, prior, ids, teacher, scores, mask, rank_weights)

    def loss(net, batch):
        idx = ids[batch]
        return distill.objective(
            mx,
            nn,
            net(features[idx]),
            prior[idx],
            teacher[batch],
            scores[batch],
            mask[batch],
            rank_weights[batch],
            rank_target=None if rank_target is None else rank_target[batch],
        )

    value_and_grad = nn.value_and_grad(tail, loss)

    def update(batch):
        value, grads = value_and_grad(tail, batch)
        grads, norm = optim.clip_grad_norm(grads, FIT["clip_global_norm"])
        optimizer.update(tail, grads)
        return value, norm

    step = mx.compile(update, inputs=state, outputs=state)
    batch = FIT["batch"]
    for epoch, order in enumerate(shuffles(seed, len(weights), shuffle_sha), 1):
        loss_sum = 0.0
        updates = 0
        for start in range(0, len(order), batch):
            if time.monotonic() >= deadline:
                raise TimeoutError("Active fit budget exhausted")
            indices = order[start : start + batch]
            value, norm = step(mx.array(indices.astype(np.int32)))
            mx.eval(state, value, norm)
            v = float(value.item())
            if not math.isfinite(v) or not math.isfinite(float(norm.item())):
                raise ValueError("Nonfinite loss or gradient")
            loss_sum += v * len(indices)
            updates += 1
        mlx._copy_mlx_layers_to_torch(mx, tail.layers, layers)
        if not all(torch.isfinite(p).all().item() for p in model.parameters()):
            raise ValueError("Nonfinite parameters")
        yield (
            model,
            {
                "epoch": epoch,
                "seed": seed,
                "updates": updates,
                "visits": len(order),
                "loss": loss_sum / len(order),
            },
        )


def decode(output, records):
    """One raw sigmoid vector per neural play and one native pick per decision."""
    picks, probabilities = [], []
    offset = 0
    for row in records:
        n = len(row["eq"])
        if not row["exact"]:
            probabilities.append(
                np.frombuffer(output, dtype="<f4", count=5 * n, offset=offset)
            )
            offset += 20 * n
        pick = int(np.frombuffer(output, dtype="<u4", count=1, offset=offset)[0])
        if pick >= n:
            raise ValueError("Native pick out of range")
        picks.append(pick)
        offset += 4
    if offset != len(output):
        raise ValueError("Unexpected validation output size")
    raw = np.concatenate(probabilities)
    if not np.all((0 <= raw) & (raw <= 1)):
        raise ValueError("Invalid native output")
    return picks, raw


def metrics(records, picks, raw, reference):
    losses = []
    changed = 0
    for row, pick in zip(records, picks, strict=True):
        if row["exact"] and pick != row["parent"]:
            raise ValueError("Terminal mismatch")
        losses.append(max(row["eq"]) - row["eq"][pick])
        changed += int(pick != row["parent"])
    return {
        "pr": 500 * math.fsum(losses) / len(losses),
        "probability_rmse": float(
            np.sqrt(np.mean(np.square(raw.astype(np.float64) - reference)))
        ),
        "changed": changed,
        "decisions": len(losses),
        "plays": sum(len(r["eq"]) for r in records),
    }


class Validation:
    def __init__(self, exe, records):
        self.exe = exe
        self.records = records
        self.payload = b"".join(
            (json.dumps({"candidates": r["candidates"]}) + "\n").encode()
            for r in records
        )
        self.reference = None
        self.picks = None

    def score(self, binary, timeout):
        proc = subprocess.run(
            [self.exe, binary],
            input=self.payload,
            stdout=subprocess.PIPE,
            check=True,
            timeout=timeout,
        )
        picks, raw = decode(proc.stdout, self.records)
        if self.reference is None:
            if picks != [r["parent"] for r in self.records]:
                raise ValueError("Native parent choices disagree with the label bank")
            self.reference = raw
        if raw.shape != self.reference.shape:
            raise ValueError("Changed native probability coverage")
        result = metrics(self.records, picks, raw, self.reference)
        self.picks = picks
        return result


def rank(stats):
    return tuple(stats[key] for key in ("pr", "probability_rmse", "seed", "epoch"))


def publish(out, selected, meta):
    folder = out / meta["arm"]
    folder.mkdir()
    pt = folder / "selected.pt"
    binary = folder / "selected.bin"
    selected.save(str(pt), train_params=meta)
    restored = fit.ProbNetwork.load(str(pt)).eval()
    if not all(
        torch.equal(value, restored.state_dict()[name])
        for name, value in selected.state_dict().items()
    ):
        raise ValueError("Checkpoint changed during reload")
    fit.export_live(restored, str(binary))
    study.checked(binary, meta["export_sha256"])
    return {"checkpoint_sha256": study.digest(pt), **meta}


def fit_both(folder, out, plan, progress):
    torch.set_num_threads(1)
    if distill.TEMPERATURE != FIT["temperature"] or FIT["frozen_hidden_layers"] != 3:
        raise ValueError("Unexpected objective settings")
    spec = study.PLAN["parent"]
    parent = fit.ProbNetwork.load(
        str(study.checked(study.ROOT / spec["checkpoint"], spec["sha256"]))
    ).eval()
    binary = out / "current.bin"
    fit.export_live(parent, str(binary))
    study.checked(binary, spec["export_sha256"])

    def read(split):
        name = split + ".jsonl"
        return list(rows(study.checked(folder / name, plan["labels"]["files"][name])))

    valid = Validation(Path(plan["validator"]), read("valid"))
    baseline = valid.score(binary, timeout=600)
    expected = study.SPLIT["partitions"]["valid"]
    if (
        baseline["plays"] != expected["legal_alternatives"]
        or baseline["decisions"] != expected["retained"]
        or valid.reference.size != 5 * (expected["legal_alternatives"] - 2)
    ):
        raise ValueError("Incomplete validation")
    progress("cache", baseline=baseline)
    arrays, weights = training_bank(parent, read("train"))
    curve = []
    best = {}
    spent = {arm: 0.0 for arm in FIT["arms"]}
    cap = LIMITS["minutes_per_arm"] * 60
    for arm, seed in schedule():
        start = time.monotonic()
        deadline = start + cap - spent[arm]
        progress("fit", arm=arm, seed=seed, completed=len(curve))
        for model, stats in epochs(parent, arrays, weights[arm], seed, deadline):
            fit.export_live(model, str(binary))
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"{arm} fit budget exceeded")
            result = valid.score(binary, timeout=remaining)
            if time.monotonic() > deadline:
                raise TimeoutError(f"{arm} validation budget exceeded")
            entry = {
                **stats,
                **result,
                "arm": arm,
                "export_sha256": study.digest(binary),
            }
            curve.append(entry)
            if arm not in best or rank(entry) < rank(best[arm][0]):
                best[arm] = entry, copy.deepcopy(model)
            write_json(out / "curve.json", curve)
            progress("epoch", latest=entry, completed=len(curve))
        spent[arm] += time.monotonic() - start
        if spent[arm] > cap:
            raise TimeoutError(f"{arm} budget exceeded")
    selected = {}
    for arm in FIT["arms"]:
        history = [r for r in curve if r["arm"] == arm]
        for field, key in (
            ("plays", "validation_plays_per_arm"),
            ("visits", "decision_visits_per_arm"),
            ("updates", "updates_per_arm"),
        ):
            if (
                len(history) != LIMITS["validation_passes_per_arm"]
                or sum(r[field] for r in history) != LIMITS[key]
            ):
                raise ValueError(f"Unmatched {arm} {field} budget")
        stats, model = best[arm]
        selected[arm] = publish(
            out,
            model,
            {
                **stats,
                "protocol": study.PLAN["protocol"],
                "manifest": plan["labels"]["manifest"],
            },
        )
    binary.unlink()
    return {
        "baseline": baseline,
        "selected": selected,
        "curve": curve,
        "active_seconds": spent,
    }
