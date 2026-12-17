"""Check the frozen P1 inputs and compute the paired contact ranking weights.

The CLI only inspects development data and assets. It never evaluates a board.
"""

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "experiments" / "suite"
PLAN_SHA256 = "bb1244cd5971bdf665c1ebcfee8f1489f4046ed7152b2d0f26e8707fd024e12c"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Digest mismatch for {path.name}")
    return path


def load(path, expected):
    return json.loads(checked(path, expected).read_bytes())


PLAN = load(SUITE / "suite-contact-01.json", PLAN_SHA256)
SPLIT = load(SUITE / PLAN["split"]["receipt"], PLAN["split"]["sha256"])
REVIEW = PLAN["review"]
FIT = PLAN["fit"]
TRAIN = SPLIT["partitions"]["train"]
GAMES = range(TRAIN["first_game"], TRAIN["first_game"] + TRAIN["games"])


@dataclass(frozen=True)
class Review:
    game: int
    turn: int
    slot: int
    expert: int
    parent: int
    seeds: range


def training_indices(row):
    """Teacher order, with the original parent retained even outside the top four."""
    eq, parent = row["eq"], row["parent"]
    if (
        len(eq) < 2
        or type(parent) is not int
        or parent not in range(len(eq))
        or not all(math.isfinite(e) and abs(e) <= 3 for e in eq)
    ):
        raise ValueError("Invalid teacher equities or parent choice")
    indices = sorted(range(len(eq)), key=eq.__getitem__, reverse=True)[
        : FIT["shortlist"]
    ]
    if parent not in indices:
        indices[-1] = parent
    return indices


def review_sample(rows):
    """Select training-only comparisons from full legal lists in frozen order."""
    groups = {slot: [] for slot in REVIEW["slots"]}
    seen = set()
    for row in rows:
        game, turn, slot = row["game"], row["turn"], row["slot"]
        if (
            any(type(n) is not int for n in (game, turn, slot))
            or game not in GAMES
            or turn < 0
            or slot not in range(1, 17)
            or (game, turn) in seen
        ):
            raise ValueError("Invalid or repeated training decision")
        seen.add((game, turn))
        eq, parent = row["eq"], row["parent"]
        expert = training_indices(row)[0]
        gap = (eq[expert] - eq[parent]) * 1000
        if slot in groups and REVIEW["min_meq"] <= gap < REVIEW["exclude_from_meq"]:
            token = f"{REVIEW['order_key']}/{slot}/{game}/{turn}".encode("ascii")
            groups[slot].append(
                (hashlib.sha256(token).digest(), game, turn, expert, parent)
            )
    cap = REVIEW["per_slot_cap"]
    blocks = REVIEW["blocks"]
    for i, (slot, items) in enumerate(groups.items()):
        for j, (_, game, turn, expert, parent) in enumerate(sorted(items)[:cap]):
            start = REVIEW["seed_base"] + (i * cap + j) * blocks
            yield Review(game, turn, slot, expert, parent, range(start, start + blocks))


def confirmed(review, blocks):
    """Each block contains (common seed, expert play mean, parent play mean)."""
    differences = []
    for expected, (seed, expert, parent) in zip(review.seeds, blocks, strict=True):
        if seed != expected or not all(map(math.isfinite, (expert, parent))):
            raise ValueError("Invalid paired block or seed")
        differences.append(1000 * (expert - parent))
    mean = statistics.fmean(differences)
    se = statistics.stdev(differences) / math.sqrt(len(differences))
    return mean >= REVIEW["min_paired_mean_meq"] and mean > REVIEW["se_multiplier"] * se


def ranking_weights(rows, results):
    """Return both arms in input order. Exact-only rows are removed before fitting."""
    rows = list(rows)
    if len(rows) != PLAN["limits"]["trainable_decisions"]:
        raise ValueError("Incomplete training population")
    ids = [(r["game"], r["turn"]) for r in rows]
    if ids != sorted(ids):
        raise ValueError(
            "Keep the original game and turn order before applying the shuffle"
        )
    sample = list(review_sample(rows))
    if set(results) != set(sample):
        raise ValueError("Rollout results do not match the fixed review sample")
    hits = [r for r in sample if confirmed(r, results[r])]
    if {r.slot for r in hits} != set(REVIEW["slots"]):
        raise ValueError("At least one target slot has no confirmed errors")
    selected = {(r.game, r.turn) for r in hits}
    base = FIT["base_weight"]
    weights = [
        FIT["confirmed_weight"] if (row["game"], row["turn"]) in selected else base
        for row in rows
    ]
    scale = len(rows) / sum(weights)
    return {"broad": [base] * len(rows), "targeted": [w * scale for w in weights]}


def coverage(bank):
    """Count only development files. The digest of the manifest binds the split."""
    checked(bank / "manifest.json", SPLIT["manifest_sha256"])
    counts = Counter()
    for split, name in (("train", "training"), ("valid", "validation")):
        part = SPLIT["partitions"][split]
        file = checked(bank / PLAN["split"][name], part["sha256"])
        slots = Counter()
        plays = 0
        with file.open("rb") as stream:
            for line in stream:
                row = json.loads(line)
                slots[str(row["slot"])] += 1
                choices = row["candidates"]
                plays += len(choices)
                # The mover is positive, including the bar at index 25.
                terminal = sum(max(b[1:]) == 0 for b in choices)
                if terminal:
                    if terminal != len(choices):
                        raise ValueError("Unexpected mix of terminal and neural plays")
                    counts["exact_plays"] += terminal
                    continue
                counts["teacher_nonterminal"] += len(choices)
                if split == "train":
                    counts["trainable_decisions"] += 1
                    counts["train_shortlist_plays"] += min(
                        len(choices), FIT["shortlist"]
                    )
                else:
                    counts["validation_nonterminal"] += 1
        if (
            slots != part["contact_slots"]
            or slots.total() != part["retained"]
            or plays != part["legal_alternatives"]
        ):
            raise ValueError(f"Wrong {split} coverage")
    return counts


def orders(seed, size):
    """Use one independent PCG64 stream per run, continuing across epochs."""
    import numpy as np

    rng = np.random.Generator(np.random.PCG64(seed))
    for _ in range(FIT["epochs"]):
        yield rng.permutation(size).astype("<u4")


def budget(counts):
    n = counts["trainable_decisions"]
    for seed, expected in FIT["shuffle_sha256"].items():
        h = hashlib.sha256()
        for order in orders(int(seed), n):
            h.update(order.tobytes())
        if h.hexdigest() != expected:
            raise ValueError(f"Unexpected shuffle for seed {seed}")
    passes = len(FIT["shuffle_sha256"]) * FIT["epochs"]
    return {
        **counts,
        "updates_per_arm": passes * math.ceil(n / FIT["batch"]),
        "decision_visits_per_arm": passes * n,
        "validation_passes_per_arm": passes,
        "validation_plays_per_arm": passes
        * SPLIT["partitions"]["valid"]["legal_alternatives"],
        "review_trial_plays_max": 2
        * REVIEW["blocks"]
        * REVIEW["trials_per_block"]
        * len(REVIEW["slots"])
        * REVIEW["per_slot_cap"],
    }


def preflight(bank, dojo_data, gnubg, gnubg_data):
    parent = PLAN["parent"]
    checked(ROOT / parent["checkpoint"], parent["sha256"])
    checked(dojo_data / "puretd" / parent["export"], parent["export_sha256"])
    teacher = PLAN["teacher"]
    checked(gnubg, teacher["sha256"])
    for filename, expected in teacher["data_sha256"].items():
        checked(gnubg_data / filename, expected)
    assets = dojo_data / "neongammon-5.0.0/assets"
    files = [*assets.glob("models/*.weights.best"), assets / "data/bearoff_1sided.db"]
    actual = hashlib.sha256(b"".join(bytes.fromhex(digest(p)) for p in sorted(files)))
    if actual.hexdigest() != REVIEW["asset_set_sha256"]:
        raise ValueError("Changed Stage 11R assets")
    audit = load(
        dojo_data / SPLIT["run"] / "audit.json", SPLIT["neondojo"]["audit_sha256"]
    )
    if (
        audit["manifest"] != SPLIT["manifest_sha256"]
        or audit["cross_split_overlaps"]
        or audit["protected_overlaps"]
    ):
        raise ValueError("Unverified development split")
    computed = budget(coverage(bank))
    for key, value in computed.items():
        if PLAN["limits"][key] != value:
            raise ValueError(f"Budget mismatch for {key}")
    return computed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=ROOT / SPLIT["bank"])
    for arg in ("dojo-data", "gnubg", "gnubg-data"):
        parser.add_argument("--" + arg, type=Path, required=True)
    print(json.dumps(preflight(**vars(parser.parse_args())), indent=2, sort_keys=True))
