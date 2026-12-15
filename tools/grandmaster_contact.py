"""Paired 5L-Wide contact experiment. See experiments/grandmaster/CONTACT.md."""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backgammon_engine import BoardState, get_legal_plays, pip_count
from encoding import MY_OFF_INDEX, OPP_OFF_INDEX, Perspective196Encoder
from tools.grandmaster_scores import BASE, paired_pr, read

SUITES = (
    "containment",
    "snake",
    "Positions XG gets wrong",
    "21 backgame",
    "31 backgame",
    "42 backgame",
    "53 backgame",
)


def board_key(b):
    """Match the same position with the two players interchanged."""
    flipped = (b[25], *(-v for v in b[24:0:-1]), b[0])
    return min(tuple(b), flipped)


def state(b):
    # The reference file always puts the player on roll on the positive side.
    pts = b[1:25]
    bars = [b[25], b[0]]
    off = [
        15 - bars[i] - sum(max(0, sign * p) for p in pts)
        for i, sign in enumerate((1, -1))
    ]
    if min(off) < 0:
        raise ValueError("invalid checker count")
    return BoardState(list(pts), bars, off)


def feature_key(x):
    # All features are half-integers except off counts, which are in fifteenths.
    # This tolerates a 1 ULP difference between the Python and C encoders.
    return np.rint(x * 30).astype("<i2").tobytes()


def protect(record, blocked):
    root = state(record["board"])
    boards = [root]
    if record["kind"] == "checker":
        boards.extend(s for _, s in get_legal_plays(root, tuple(record["dice"])))
    encoder = Perspective196Encoder()
    for b in boards:
        for turn in (0, 1):
            b.turn = turn
            blocked.add(feature_key(encoder.encode(b)))


def eligible(r):
    b = r["board"]
    if (
        r.get("away1")
        or r.get("away2")
        or r["cube_owner"] not in ("centered", "player", "opponent")
    ):
        return False
    if not (
        b[0]
        or b[25]
        or max((i for i in range(1, 25) if b[i] > 0), default=0)
        > min((i for i in range(1, 25) if b[i] < 0), default=25)
    ):
        return False
    if r["kind"] == "checker":
        return (
            bool(r.get("dice"))
            and sum(m.get("eval_level") == "Rollout" for m in r["moves"]) >= 2
        )
    return (
        r["kind"] == "cube"
        and r.get("eval_level") == "Rollout"
        and not r.get("is_beaver")
        and r["cube_owner"] != "opponent"
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split(source, dest, exclusions):
    """Freeze different board sets for initial and final evaluation before training."""
    used = {
        board_key(json.loads(line)["board"])
        for p in exclusions
        for line in p.read_text().splitlines()
    }
    if not used:
        raise ValueError("empty pilot exclusion")
    meta = {"prior_boards": len(used), "sources": {}, "files": {}}
    blocked = set()
    for phase in ("a", "d"):
        (dest / phase / "refs").mkdir(parents=True, exist_ok=False)
    for i, suite in enumerate(SUITES):
        name = f"{suite} rollout.jsonl"
        pool = defaultdict(list)
        for file in [name, "snake broad rollout.jsonl"] if suite == "snake" else [name]:
            path = source / file
            meta["sources"][file] = digest(path)
            with path.open() as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        if eligible(r):
                            pool[r["kind"]].append(line.strip())
        chosen = {"a": [], "d": []}
        for kind, cap in [
            ("checker", 240 if i < 3 else 60),
            ("cube", 120 if i < 3 else 8),
        ]:
            # Hash order before alternating. A repeated board (even with new
            # dice, cube or source) can contribute at most one record.
            n = 0
            for line in sorted(
                pool[kind], key=lambda s: hashlib.sha256(s.encode()).digest()
            ):
                if n == cap * 2:
                    break
                record = json.loads(line)
                key = board_key(record["board"])
                if key not in used:
                    used.add(key)
                    protect(record, blocked)
                    chosen[("a", "d")[n % 2]].append(line)
                    n += 1
        for phase, lines in chosen.items():
            path = dest / phase / "refs" / name
            with path.open("x") as f:
                f.writelines(s + "\n" for s in lines)
            meta["files"][str(path.relative_to(dest))] = {
                "count": len(lines),
                "sha256": digest(path),
            }
    with (dest / "blocked.bin").open("xb") as f:
        f.writelines(sorted(blocked))
    meta["blocked"] = {"features": len(blocked), "sha256": digest(dest / "blocked.bin")}
    (dest / "split.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def score(paths, extreme=False, pre_bearoff=False):
    """Each depth has its own common support across all the requested networks."""
    files = [read(p) for p in paths]
    if len(files) < 2 or any(f.keys() != files[0].keys() for f in files[1:]):
        raise ValueError("need matching decision files")
    report = {"models": [p.stem for p in paths]}
    for tier in ("0-ply", BASE):
        groups = defaultdict(list)
        for key in sorted(files[0]):
            suite = files[0][key][tier]["suite"]
            rows = [f[key][tier] for f in files]
            if any(row["suite"] != suite for row in rows):
                raise ValueError("inconsistent decision sources")
            names = [key[-1], key[-1] + "/" + suite]
            if (extreme or pre_bearoff) and key[-1] == "checker":
                pos = state(key[0])
                white, black = pip_count(pos)
                if pre_bearoff and not any(pos.off) and white - black >= 170:
                    names += [
                        "checker/pre",
                        "checker/pre200" if white - black >= 200 else "checker/pre170",
                    ]
                if abs(white - black) >= 140:
                    names += [
                        "checker/extreme",
                        "checker/trailing" if white > black else "checker/leading",
                    ]
            for name in names:
                groups[name].append((key[0], [r["loss"] for r in rows]))
        report[tier] = {}
        for name, entries in groups.items():
            common = [(b, losses) for b, losses in entries if None not in losses]
            values = {
                "total": len(entries),
                "graded": len(common),
                "missing": [
                    sum(loss[j] is None for b, loss in entries)
                    for j in range(len(files))
                ],
            }
            if common:
                for j, p in enumerate(paths):
                    for k in range(j + 1, len(paths)):
                        pairs = [(b, loss[j], loss[k]) for b, loss in common]
                        values[p.stem + "_vs_" + paths[k].stem] = paired_pr(pairs)
            report[tier][name] = values
    return report


def load_blocked(dest):
    manifest = json.loads((dest / "split.json").read_text())
    for name, info in manifest["files"].items():
        if digest(dest / name) != info["sha256"]:
            raise ValueError(f"changed evaluation pool {name}")
    path = dest / "blocked.bin"
    if digest(path) != manifest["blocked"]["sha256"]:
        raise ValueError("changed exclusion list")
    with path.open("rb") as f:
        keys = set(iter(lambda: f.read(196 * 2), b""))
    if not keys or len(keys) != manifest["blocked"]["features"]:
        raise ValueError("invalid exclusion list")
    return keys


def clean_triples(x, tags, blocked):
    """The bank writes all roots first, followed by two alternatives per root."""
    n = len(tags) // 3
    if (
        n == 0
        or len(x) != 3 * n
        or not (np.all(tags[:n] == 2) and np.all(tags[n:] == 4) and len(tags) == 3 * n)
    ):
        raise ValueError("expected one hard root and two successors per decision")
    seen = set()
    triples = []
    for i in range(n):
        group = [i, n + 2 * i, n + 2 * i + 1]
        keys = {feature_key(x[j]) for j in group}
        if len(keys) == 3 and not (keys & blocked or keys & seen):
            triples.append(group)
            seen.update(keys)
    return np.asarray(triples, dtype=np.int64).reshape(-1, 3)


def pre_bearoff_groups(x, triples, meta):
    """Independently verify the full bank and split only eligible triples by deficit."""
    if (
        meta.get("pre_bearoff") != "single-runner-170-200-v1"
        or meta.get("seed") != 840100
    ):
        raise ValueError("unexpected pre-bearoff generator or seed")
    if len(x) != 480 or np.any(x[:, [MY_OFF_INDEX, OPP_OFF_INDEX]]):
        raise ValueError("unexpected bank size or checker already borne off")
    gaps = pip_deficits(x[:160])
    if (gaps < 170).any() or np.count_nonzero(gaps >= 200) != 80:
        raise ValueError("pre-bearoff gap quotas do not match")
    high = gaps[triples[:, 0]] >= 200
    groups = triples[~high], triples[high]
    if min(map(len, groups)) < 64:
        raise ValueError("fewer than 64 eligible triples in a pip band")
    return groups


def bank_data(dest, blocked, *, extreme=False, pre_bearoff=False):
    from tools.grandmaster_prob5 import check_rows

    with np.load(dest / "b/hard.npz", allow_pickle=False) as data:
        meta = json.loads(data["meta"].item())
        x, y, tags = data["x"], data["tgt"], data["tag"]
    check_rows(x, y)
    if (
        extreme
        and pre_bearoff
        or extreme != (meta.get("extreme_sample") is not None)
        or pre_bearoff != (meta.get("pre_bearoff") is not None)
    ):
        raise ValueError("the bank and experiment use different sampling rules")
    if (
        meta["mode"] != "prob5"
        or meta["partial"]
        or not meta["trapped_contact"]
        or meta["rollout"]["trials"] < 324
        or meta["rollout"]["vr_plies"] < 8
        or meta["rollout"]["truncate_plies"] != (32 if pre_bearoff else 16)
    ):
        raise ValueError("incompatible hard bank")
    return x, y, clean_triples(x, tags, blocked), meta


def audit(dest, extreme=False, pre_bearoff=False):
    blocked = load_blocked(dest)
    x, _y, triples, meta = bank_data(
        dest, blocked, extreme=extreme, pre_bearoff=pre_bearoff
    )
    if extreme:
        verify_extreme(x[: len(x) // 3], meta)
    summary = {
        "eligible_triples": len(triples),
        "raw_rows": len(x),
        "mining": meta,
        "bank_sha256": digest(dest / "b/hard.npz"),
    }
    if pre_bearoff:
        groups = pre_bearoff_groups(x, triples, meta)
        summary["eligible_by_band"] = list(map(len, groups))
    elif len(triples) < 1024:
        raise ValueError(f"insufficient independent targets: {len(triples)}")
    with (dest / "b/audit.json").open("x") as f:
        json.dump(summary, f, indent=2)
    return summary


def train(dest, seed, extreme=False, pre_bearoff=False):
    """A fixed shared TD sample isolates the effect of replacing anchor labels."""
    import random

    import torch

    from model import ProbNetwork, prob5_postprocess
    from puretd.training.mlx_trainer import MlxProb5Trainer
    from puretd.training.threaded_collect import ThreadedCollector
    from tools.export_bgnv_stdlib import export_pt_to_bgnv
    from tools.grandmaster_prob5 import DEFAULT, check_rows, drift_meq
    from trainer import (
        DEFAULT_MAX_EPISODE_PLIES,
        _atomic_torch_save,
        snapshot_model_payload,
    )

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    folder = dest / "c" / str(seed)
    blocked = load_blocked(dest)
    bank = dest / "b/hard.npz"
    audit_record = json.loads((dest / "b/audit.json").read_text())
    if digest(bank) != audit_record["bank_sha256"]:
        raise ValueError("bank changed after audit")
    bx, by, triples, meta = bank_data(
        dest, blocked, extreme=extreme, pre_bearoff=pre_bearoff
    )
    if pre_bearoff:
        groups = pre_bearoff_groups(bx, triples, meta)
        indices = np.concatenate(
            [g[rng.choice(len(g), 64, replace=False)] for g in groups]
        ).ravel()
        games, steps, repeats = 1500, 256, 16
    else:
        indices = triples[rng.choice(len(triples), 1024, replace=False)].ravel()
        games, steps, repeats = 3000, 512, 4
    folder.mkdir(exist_ok=False)
    hard_x, hard_y = bx[indices], by[indices]
    parent = ProbNetwork.load(DEFAULT)
    with torch.no_grad():
        raw = parent(torch.from_numpy(hard_x))
        anchors = prob5_postprocess(raw.sigmoid() if parent.raw_logits else raw).numpy()
    check_rows(hard_x, anchors)

    def new_trainer(net):
        return MlxProb5Trainer(
            net, lr=4e-6, pw_weight=1.0, use_mse=False, grad_clip=1.0
        )

    collector = ThreadedCollector(10, "neon")
    try:
        frozen = new_trainer(parent)
        handle = collector.submit_round(
            frozen.export_weights_memory(),
            games,
            random.Random(seed),
            oneply=True,
            jacoby=False,
            max_plies=DEFAULT_MAX_EPISODE_PLIES,
            use_arena=True,
            shared_counter=False,
            chunk_eps=4,
        )
        x, y, dropped, _ = handle.get_assembled()
        if dropped or x is None:
            raise RuntimeError(f"incomplete collection ({dropped} discarded)")
        x, y = x.copy(), y.copy()
    finally:
        collector.close()
    check_rows(x, y)
    # No evaluated position or labeled root or successor can enter the TD pool.
    excluded = blocked | {feature_key(row) for row in bx}
    allowed = np.flatnonzero([feature_key(row) not in excluded for row in x])
    count = steps * 256 - len(hard_x) * repeats
    idx = rng.choice(allowed, count, replace=False)
    inputs = np.concatenate([x[idx]] + [hard_x] * repeats)
    order = rng.permutation(len(inputs)).astype(np.int32)
    config = {
        "seed": seed,
        "parent_sha256": digest(DEFAULT),
        "bank_sha256": audit_record["bank_sha256"],
        "mining_seed": meta["seed"],
        "extreme_sample": meta.get("extreme_sample"),
        "games": games,
        "pre_bearoff": meta.get("pre_bearoff"),
        "collected": len(x),
        "excluded": len(x) - len(allowed),
        "td": count,
        "hard_unique": len(hard_x),
        "repeats": repeats,
        "steps": steps,
        "batch": 256,
        "lr": 4e-6,
        "anchor_mae": float(np.abs(anchors - hard_y).mean()),
        "input_sha256": hashlib.sha256(inputs).hexdigest(),
        "order_sha256": hashlib.sha256(order).hexdigest(),
    }
    np.savez(folder / "plan.npz", td_indices=idx, hard_indices=indices, order=order)
    summary = {"config": config}
    for arm, labels in (("control", anchors), ("expert", hard_y)):
        net = ProbNetwork.load(DEFAULT)
        trainer = new_trainer(net)
        targets = np.concatenate([y[idx]] + [labels] * repeats)
        check_rows(inputs, targets)
        loss, _ = trainer.train_round(
            inputs, targets, order, 256, return_batch_losses=False
        )
        trainer.sync_to_torch(net)
        if not np.isfinite(loss) or not all(
            torch.isfinite(p).all() for p in net.parameters()
        ):
            raise ValueError("nonfinite training update")
        path = folder / (arm + ".pt")
        _atomic_torch_save(
            str(path), snapshot_model_payload(net, dict(config, arm=arm))
        )
        export_pt_to_bgnv(path, path.with_suffix(".bin"))
        summary[arm] = {
            "bce": float(loss),
            "sha256": digest(path),
            "drift_td_meq": drift_meq(parent, net, x[idx[:4096]]),
            "drift_hard_meq": drift_meq(parent, net, hard_x),
        }
    (folder / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def pip_deficits(rows):
    """Positive when the player on roll is behind in the race."""
    sides = rows.reshape(-1, 2, 98)
    points = sides[:, :, :96].reshape(-1, 2, 24, 4)
    checkers = points[:, :, :, :3].sum(axis=3) + 2 * points[:, :, :, 3]
    # The bar feature is half the count. A checker on the bar travels 25 pips.
    own = checkers[:, 0] @ np.arange(1, 25) + 50 * sides[:, 0, 96]
    other = checkers[:, 1] @ np.arange(24, 0, -1) + 50 * sides[:, 1, 96]
    return own - other


def pip_gaps(rows):
    return np.abs(pip_deficits(rows))


def verify_extreme(roots, meta):
    """Check all four quotas directly from the features, independently of Rust."""
    gap = pip_deficits(roots)
    bar = (roots[:, 96] + roots[:, 194]) > 0
    quotas = np.bincount((gap < 0) + 2 * bar, minlength=4).tolist()
    n = len(roots)
    expected = [n - n // 4 - n // 10 - n // 20, n // 4, n // 10, n // 20]
    if n != 1088 or meta["seed"] != 731020 or meta["extreme_sample"] != [140, expected]:
        raise ValueError("unexpected extreme sample configuration")
    if (np.abs(gap) < 140).any() or quotas != expected:
        raise ValueError("extreme contact gaps or quotas do not match")


def describe(dest):
    """Post-hoc comparison only. No scores or evaluation rows enter training."""
    load_blocked(dest)
    with np.load(dest / "b/hard.npz", allow_pickle=False) as data:
        roots = data["x"][data["tag"] == 2]
    encoder = Perspective196Encoder()
    path = dest / "d/refs/snake rollout.jsonl"
    snake = np.stack(
        [
            encoder.encode(state(r["board"]))
            for r in map(json.loads, path.read_text().splitlines())
            if r["kind"] == "checker"
        ]
    )

    def profile(rows):
        deficits = pip_deficits(rows)
        gaps = np.abs(deficits)
        pre = (rows[:, MY_OFF_INDEX] + rows[:, OPP_OFF_INDEX]) == 0
        return {
            "roots": len(rows),
            "bar": int(np.count_nonzero(rows[:, 96] + rows[:, 194])),
            "any_borne_off": int(
                np.count_nonzero(rows[:, MY_OFF_INDEX] + rows[:, OPP_OFF_INDEX])
            ),
            "median_gap": float(np.median(gaps)),
            "gap_ge_60": int(np.count_nonzero(gaps >= 60)),
            "trailing_170_199_pre": int(
                np.count_nonzero((deficits >= 170) & (deficits < 200) & pre)
            ),
            "trailing_200_pre": int(np.count_nonzero((deficits >= 200) & pre)),
            "gap_ge_140": int(np.count_nonzero(gaps >= 140)),
            "trailing": int(np.count_nonzero(deficits > 0)),
        }

    result = {"mined": profile(roots), "snake": profile(snake)}
    for plan in sorted((dest / "c").glob("*/plan.npz")):
        with np.load(plan, allow_pickle=False) as data:
            result[plan.parent.name] = profile(roots[data["hard_indices"][::3]])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    s = sub.add_parser("split")
    s.add_argument("source", type=Path)
    s.add_argument("dest", type=Path)
    s.add_argument("exclusions", nargs="+", type=Path)
    score_parser = sub.add_parser("score")
    score_parser.add_argument("paths", nargs="+", type=Path)
    sub.add_parser("describe").add_argument("dest", type=Path)
    audit_parser = sub.add_parser("audit")
    audit_parser.add_argument("dest", type=Path)
    train_parser = sub.add_parser("train")
    train_parser.add_argument("dest", type=Path)
    train_parser.add_argument("seed", type=int)
    for command in (score_parser, audit_parser, train_parser):
        mode = command.add_mutually_exclusive_group()
        mode.add_argument("--extreme", action="store_true")
        mode.add_argument("--pre-bearoff", action="store_true")
    args = vars(parser.parse_args())
    run = {
        "split": split,
        "score": score,
        "audit": audit,
        "describe": describe,
        "train": train,
    }[args.pop("action")]
    print(json.dumps(run(**args), indent=2))


if __name__ == "__main__":
    main()
