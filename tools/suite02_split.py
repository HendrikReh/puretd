"""Freeze and independently check the second whole-game contact bank."""

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import suite02 as protocol
import suite02_games as games
import suite02_history as history
import suite_contact as study
import suite_labels as labels
import suite_splits as split

FILES = {
    "test": "sealed/test.jsonl",
    "validation": "valid.jsonl",
    "train": "train.jsonl",
}
RAW_SHA = "e40d73fbeec4329301e83c5cb20d35cc586a0dcbc6139666f3d6b2023b29ce0a"


def select(part, eligible, limit, experiment=protocol.CONTACT02):
    if len(eligible) < limit:
        raise ValueError(f"Insufficient {part} decisions: {len(eligible)} < {limit}")
    if part == "test":
        return eligible

    def order(row):
        return hashlib.sha256(
            f"{experiment.name}/{part}/{row['game']}/{row['turn']}".encode("ascii")
        ).digest()

    selected = sorted(eligible, key=order)[:limit]
    return sorted(selected, key=lambda r: (r["game"], r["turn"]))


def build(bank, raw, blocked, deadline, experiment=protocol.CONTACT02):
    (bank / "sealed").mkdir(parents=True, mode=0o700)
    stream = games.games(raw, experiment=experiment)
    earlier = set()
    partitions = {}
    for part in games.PARTS:
        scope, roots, eligible, counts = set(), set(), [], Counter()
        for i in games.game_ids(part):
            protocol.remaining(deadline)
            tag, game = next(stream)
            if tag != part or i != game["game"]:
                raise ValueError("Unexpected partition")
            for row in game["rows"]:
                status = split.keep(row, blocked, earlier, roots, scope)
                if (
                    status == "kept"
                    and part == "train"
                    and any(max(b[1:]) == 0 for b in row["candidates"])
                ):
                    status = "exact"
                counts[status] += 1
                if status == "kept":
                    eligible.append(
                        {
                            "game": i,
                            "seed": game["seed"],
                            "player": row["turn"] % 2,
                            **row,
                        }
                    )
        if part != "train":
            earlier.update(scope)
        spec = protocol.PART[part]
        target = spec.get("decisions", protocol.PART["minimum_test_decisions"])
        chosen = select(part, eligible, target, experiment)
        path = bank / FILES[part]
        digest = labels.write_rows(path, chosen)
        partitions[part] = {
            **spec,
            "counts": dict(counts),
            "retained": len(chosen),
            "legal_alternatives": sum(len(r["candidates"]) for r in chosen),
            "sha256": digest,
        }
        print(part, partitions[part], flush=True)
        del scope, eligible, chosen
    if next(stream, None) is not None:
        raise ValueError("Unexpected extra game")
    return partitions


def audit(
    bank, raw, partitions, blocked, queries, deadline, experiment=protocol.CONTACT02
):
    """Independently reconstruct earlier scopes and retained rows, including dropped turns."""
    remaining = set(queries)
    earlier = set()
    stream = games.games(raw, experiment=experiment)
    for part in games.PARTS:
        seen, scope, rows = set(), set(), []
        info = partitions[part]
        for i in games.game_ids(part):
            protocol.remaining(deadline)
            tag, game = next(stream)
            if tag != part or game["game"] != i:
                raise ValueError("Unexpected partition")
            for r in game["rows"]:
                root = split.key(r["board"])
                after = {split.key(b) for b in r["candidates"]}
                ids = after | {root}
                if not ids <= queries:
                    raise ValueError("Identity missing from queries")
                remaining.difference_update(ids)
                scope.update(ids)
                if (
                    r["slot"] not in range(1, 17)
                    or len(r["candidates"]) < 2
                    or root in seen
                    or ids & blocked
                    or ids & earlier
                ):
                    continue
                seen.add(root)
                if part == "train" and any(
                    not any(n > 0 for n in b[1:]) for b in r["candidates"]
                ):
                    continue
                rows.append(
                    {"game": i, "seed": game["seed"], "player": r["turn"] % 2, **r}
                )
        if part != "train":
            earlier.update(scope)
        if part != "test":
            ordered = sorted(
                (
                    hashlib.sha256(
                        f"{experiment.name}/{part}/{r['game']}/{r['turn']}".encode()
                    ).hexdigest(),
                    j,
                )
                for j, r in enumerate(rows)
            )
            keep = {j for _, j in ordered[: protocol.PART[part]["decisions"]]}
            rows = [r for j, r in enumerate(rows) if j in keep]
        with study.checked(bank / FILES[part], info["sha256"]).open("rb") as f:
            if (
                len(rows) != info["retained"]
                or sum(len(r["candidates"]) for r in rows) != info["legal_alternatives"]
            ):
                raise ValueError("Coverage mismatch")
            for expected, line in zip(rows, f, strict=True):
                if json.loads(line) != expected:
                    raise ValueError("Wrong bank selection or order")
        del rows, scope
    if remaining or next(stream, None) is not None:
        raise ValueError("Unused queries or extra games")
    # Export an identity-only guard for training reviews. The reviewers
    # never see the held-out trajectories or the checker bank.
    with (bank.parent / "earlier.bin").open("xb") as stream:
        stream.writelines(sorted(earlier))
    return {
        "legal_and_route_mismatches": 0,
        "protected_overlaps": 0,
        "cross_partition_overlaps": 0,
    }


def freeze(out, deadline, sources, experiment=protocol.CONTACT02):
    raw = out / "proposed.jsonl"
    old = Path(sources["data"]) / study.SPLIT["run"]
    os.environ.update(
        RAYON_NUM_THREADS="6",
        NEONDOJO_NEONGAMMON_ASSETS=str(old.parent / "neongammon-5.0.0/assets"),
    )
    archived = protocol.LOG / "suite-contact-splits-02/proposed.jsonl"
    if experiment == protocol.CONTACT02 and archived.exists():
        shutil.copyfile(study.checked(archived, RAW_SHA), raw)
    else:
        games.generate(old / "suite_contacts", raw, deadline, experiment)
    digest = study.digest(raw)
    if experiment == protocol.CONTACT02:
        study.checked(raw, RAW_SHA)
    elif digest == RAW_SHA:
        raise ValueError("Reused Contact 02 games")
    print("Generated bank", digest, flush=True)
    terminal = Counter()
    rows = (
        r
        for _, g in games.games(raw, terminal, experiment=experiment)
        for r in g["rows"]
    )
    corrections = Counter()
    queries = set(games.identities(sources["lab"], rows, deadline, corrections))
    print(
        "Verified legal lists and routing",
        len(queries),
        corrections,
        terminal,
        flush=True,
    )
    with (out / "queries.bin").open("xb") as stream:
        stream.writelines(sorted(queries))
    blocked, counts = history.intersect(out, sources, queries, deadline, experiment)
    bank = out / "bank"
    partitions = build(bank, raw, blocked, deadline, experiment)
    total = sum(partitions[p]["legal_alternatives"] for p in ("validation", "train"))
    if total > protocol.LIMIT["maximum_development_plays"]:
        raise ValueError("Development work limit")
    checks = audit(bank, raw, partitions, blocked, queries, deadline, experiment)
    study.checked(raw, digest)
    if sources != history.checked_inputs(experiment):
        raise ValueError("Source drift")
    result = {
        "protocol": experiment.sha,
        "raw_sha256": digest,
        "partitions": partitions,
        "queries": len(queries),
        "history": counts,
        "blocked": len(blocked),
        "blocked_sha256": study.digest(out / "blocked.bin"),
        "earlier_sha256": study.digest(out / "earlier.bin"),
        "terminal_audit": dict(corrections),
        "stage11r_terminal_audit": dict(terminal),
        "queries_sha256": study.digest(out / "queries.bin"),
        "development_plays": total,
        "checks": checks,
    }
    labels.write_json(bank / "manifest.json", result)
    return {**result, "manifest_sha256": study.digest(bank / "manifest.json")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retry", type=int, default=0)
    args = parser.parse_args()
    sources = history.checked_inputs()
    details = {
        "raw_sha256": RAW_SHA,
        "rule_audit": "Enforce maximum dice in both the lab and Stage 11R generator. Allow only forced last-checker hit corrections verified by Python and native C. Reject all other mismatches. Original streams unchanged.",
        "checker_sha256": study.digest(study.ROOT / "backgammon_engine.py"),
        "sources": sources,
        "workers": protocol.LIMIT["game_workers"],
        "action": "Unlabelled Stage 11R test and parent development. Check every raw legal set, whole-game split, route and historical overlap. Require full development budgets and test minimum.",
        "dice": "Python Random.random per game, reroll second opening die until unequal, high die first. Mover starts as player 0.",
        "limits": "Only eligibility counts. No test grades, checkpoint comparison or release.",
    }
    protocol.run(
        "splits",
        protocol.LIMIT["split_minutes"],
        details,
        lambda out, deadline: freeze(out, deadline, sources),
        args.retry,
    )
