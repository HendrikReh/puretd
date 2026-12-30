"""Preflight checks for TD streams, distillation banks and suite fits."""

from collections import Counter
import math

import numpy as np


def check_rolls(rolls):
    expected = {(a, b): (1 if a == b else 2) / 36 for a in range(1, 7) for b in range(a, 7)}
    if len(rolls) != 21 or dict(rolls) != expected:
        raise ValueError("Expected 21 unordered rolls with 1/36 doubles and 2/36 non-doubles")


def check_targets(targets, output, *, mover_equity=None, bounded=True):
    y = np.asarray(targets)
    if not np.isfinite(y).all():
        raise ValueError("Non-finite training targets")
    if output == "prob5":
        if y.ndim != 2 or y.shape[1] != 5:
            raise ValueError("Expected five cumulative probabilities")
        w, gw, bw, gl, bl = y.T
        if (np.any(y < -1e-6) or np.any(y > 1 + 1e-6) or np.any(bw > gw + 1e-6)
                or np.any(gw > w + 1e-6) or np.any(bl > gl + 1e-6) or np.any(gl + w > 1 + 1e-6)):
            raise ValueError("Invalid nested Prob5 training targets")
        if mover_equity is not None:
            equity = 2 * w - 1 + gw + bw - gl - bl
            if not np.allclose(-equity, mover_equity, rtol=0, atol=1e-4):
                raise ValueError("On-roll probabilities disagree with mover equity or perspective")
    elif output == "probability":
        if np.any((y < 0) | (y > 1)):
            raise ValueError("Probability target outside [0, 1]")
    elif output == "equity":
        # Self-play bootstraps a linear head. A raw estimate can overshoot.
        if bounded and np.any(np.abs(y) > 3.00001):
            raise ValueError("Money equity target outside [-3, 3] per unit of cube")
    else:
        raise ValueError(f"Unknown target unit {output}")


def check_weights(weights, label):
    values = np.asarray(weights)
    if (not np.isfinite(values).all() or np.any(values < 0)
            or not math.isfinite(float(values.sum(dtype=np.float64))) or not np.any(values > 0)):
        raise ValueError(f"{label} requires finite nonnegative weights with positive effective weight")


def regimes(enc):
    """Count positive-weight rows per slice. Slices may overlap."""
    if not np.isfinite(enc).all():
        raise ValueError("Non-finite training encodings")
    counts = Counter(rows=len(enc))
    if enc.shape[1] not in (196, 200):
        return counts
    me, opp = enc[:, :96:4] > 0, enc[:, 98:194:4] > 0
    bar = (enc[:, 96] > 0) | (enc[:, 194] > 0)
    race = ~bar & (24 - me[:, ::-1].argmax(1) <= opp.argmax(1))
    bearoff = race & ~me[:, 6:].any(1) & ~opp[:, :18].any(1)
    gammon = (enc[:, 97] == 0) | (enc[:, 195] == 0)
    backgammon = (((enc[:, 97] == 0) & (me[:, 18:].any(1) | (enc[:, 96] > 0)))
                  | ((enc[:, 195] == 0) & (opp[:, :6].any(1) | (enc[:, 194] > 0))))
    masks = dict(race=race, contact=~race, bearoff=bearoff, bar=bar,
                 gammon=gammon, backgammon=backgammon)
    if enc.shape[1] == 200:
        masks.update(centered=enc[:, 196] == 1, owned=(enc[:, 197] + enc[:, 198]) == 1)
    counts.update({name: int(mask.sum()) for name, mask in masks.items()})
    return counts


def require_coverage(counts, plan, mode):
    """Fail closed for full support. A narrow receipt names its actual scope."""
    from tools.suite_games import digest

    minimum = plan["minimum"]
    scope = plan["scope"]
    if plan["mode"] != mode or scope not in ("full", "narrow") or not minimum:
        raise ValueError("Invalid coverage scope or model mode")
    required = {"contact", "race", "bearoff", "bar", "forced_pass"}
    if mode != "dmp":
        required.update(("gammon", "backgammon"))
    if mode == "cubeful-money":
        required.update(("centered", "owned", "jacoby_on", "jacoby_off"))
    if scope == "full" and required - set(minimum):
        raise ValueError(f"Missing full coverage requirements {sorted(required - set(minimum))}")
    for key, threshold in minimum.items():
        if key not in required or type(threshold) is not int or threshold < 1:
            raise ValueError(f"Invalid coverage threshold for {key}")
        if counts.get(key, 0) < threshold:
            raise ValueError(f"Missing {key} support, {counts.get(key, 0)} < {threshold}")
    return dict(plan=plan, plan_sha256=digest(plan), counts=dict(counts))


def preflight(split, enc, train, valid, weights, plan):
    if weights is not None:
        check_weights(weights[train], "training")
        if len(valid):
            check_weights(weights[valid], "validation")
    if plan is not None and split.manifest is None:
        raise ValueError("Coverage qualification requires a frozen split")
    if split.legacy:
        return {"scope": "unvalidated-legacy"}
    from tools.suite_games import digest

    counts = Counter()
    seen = set()
    for start in range(0, len(train), 8192):
        indices = train[start:start+8192]
        if weights is not None:
            indices = indices[weights[indices] > 0]
        if not len(indices):
            continue
        counts.update(regimes(enc[indices]))
        if split.manifest:
            seen.update(split.turns[i] for i in indices)
    if split.manifest:
        for row in split.manifest["partitions"]["train"]["records"]:
            if digest(row).encode() in seen:
                counts["forced_pass"] += int(row["successors"] == [row["root"]])
                counts["jacoby_on" if row["jacoby"] else "jacoby_off"] += 1
    if plan is not None:
        return require_coverage(counts, plan, split.mode)
    return dict(scope="development", counts=dict(counts))


def observe_round(enc_chunks, tgt_chunks, valid, output, train_params):
    """Bound stream audit cost and never inspect unfilled arena slots."""
    counts = Counter()
    for enc, tgt in zip(enc_chunks, tgt_chunks, strict=True):
        remaining = 256 - counts["rows"]
        if not remaining:
            break
        idx = slice(remaining) if valid is None else valid[:remaining]
        x, y = enc[idx], tgt[idx]
        if len(x):
            if len(x) != len(y):
                raise ValueError("Misaligned self-play rows")
            check_targets(y, output, bounded=False)
            counts.update(regimes(x))
    if train_params is not None:
        previous = Counter(train_params.get("sampled_regimes", {}))
        previous.update(counts)
        train_params["sampled_regimes"] = dict(previous)
    return dict(counts)


def verify_candidate(params, plan, expected_bank, expected_split):
    """Recheck a checkpoint against independently recorded inputs and thresholds."""
    from tools.suite_games import digest

    report = params.get("bank_split") or {}
    if (report.get("status") != "verified-split" or not expected_bank or not expected_split
            or report.get("bank_sha256") != expected_bank or report.get("manifest_sha256") != expected_split
            or not report["validation"]["rows"]):
        raise ValueError("Missing or mismatched split or validation evidence")
    coverage = report["coverage"]
    if coverage.get("plan_sha256") != digest(plan) or coverage.get("plan") != plan:
        raise ValueError("Missing or changed frozen coverage thresholds")
    if not math.isfinite(params["val_loss"]) or not math.isfinite(params["val_mae"]):
        raise ValueError("Non-finite validation metrics")
    return require_coverage(coverage["counts"], plan, report["mode"])


def main():
    import argparse
    import json
    from model import load_model

    parser = argparse.ArgumentParser(description="Review candidate training support only")
    parser.add_argument("checkpoint")
    parser.add_argument("--coverage-plan", required=True)
    parser.add_argument("--bank-sha256", required=True)
    parser.add_argument("--split-sha256", required=True)
    args = parser.parse_args()
    with open(args.coverage_plan) as stream:
        plan = json.load(stream)
    params = load_model(args.checkpoint)._train_params
    print(json.dumps(verify_candidate(params, plan, args.bank_sha256, args.split_sha256), sort_keys=True))


if __name__ == "__main__":
    main()
