"""Grade only the audited Contact 02 development files with the shared teacher."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import batched

import suite02 as protocol
import suite_contact as study
import suite_fit_data as data
import suite_label_engines as engines
import suite_labels as labels

DEVELOPMENT = {"train": "train.jsonl", "validation": "valid.jsonl"}


def development(experiment=protocol.CONTACT02):
    """Never iterate the bank directory or open the checker test file."""
    previous, report = protocol.previous("splits", experiment)
    bank = previous / "bank"
    manifest = study.load(bank / "manifest.json", report["manifest_sha256"])
    if (
        manifest["protocol"] != experiment.sha
        or manifest["checks"]
        != {
            "legal_and_route_mismatches": 0,
            "protected_overlaps": 0,
            "cross_partition_overlaps": 0,
        }
        or manifest["development_plays"] > protocol.LIMIT["maximum_development_plays"]
    ):
        raise ValueError("Invalid split audit")
    for part, name in DEVELOPMENT.items():
        spec = manifest["partitions"][part]
        if spec["retained"] != protocol.PART[part]["decisions"]:
            raise ValueError("Wrong development count")
        study.checked(bank / name, spec["sha256"])
    return bank, manifest


def source_rows(path, part, experiment=protocol.CONTACT02):
    spec = protocol.PART[part]
    last = (-1, -1)
    with path.open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            game = row["game"]
            identity = game, row["turn"]
            if (
                not spec["first"] <= game < spec["first"] + spec["games"]
                or identity <= last
                or row["seed"] != experiment.seed_base + game
                or row["slot"] not in range(1, 17)
                or len(row["candidates"]) < 2
                or row["player"] != row["turn"] % 2
            ):
                raise ValueError("Out-of-split or unsorted row")
            last = identity
            yield line


def verify(bank, manifest, out, hashes, engine, experiment=protocol.CONTACT02):
    totals = Counter()
    for part, name in DEVELOPMENT.items():
        path = study.checked(out / name, hashes[name])
        for raw, row in zip(
            source_rows(bank / name, part, experiment), data.rows(path), strict=True
        ):
            data.check_full(json.loads(raw), row, engine.check_probs)
            totals[part] += 1
            n = len(row["eq"])
            totals[part + "_plays"] += n
            if row["exact"] and part == "train":
                raise ValueError("Unexpected terminal training play")
            totals["exact" if row["exact"] else "neural"] += n
            if part == "train":
                totals["shortlist"] += len(study.training_indices(row))
        spec = manifest["partitions"][part]
        if (
            totals[part] != spec["retained"]
            or totals[part + "_plays"] != spec["legal_alternatives"]
        ):
            raise ValueError("Incomplete label population")
    if totals["exact"] + totals["neural"] != manifest["development_plays"]:
        raise ValueError("Incomplete alternatives")
    return dict(totals)


def grade(out, deadline, experiment=protocol.CONTACT02):
    bank, manifest = development(experiment)
    paths, _, _ = protocol.inputs()
    study.checked(
        paths["dojo_data"] / "puretd" / study.PLAN["parent"]["export"],
        protocol.PIN["parent_bin"],
    )
    engine = engines.Engines(paths, deadline)
    hashes = {}
    with ThreadPoolExecutor(max_workers=protocol.LIMIT["label_workers"]) as pool:
        for part, name in DEVELOPMENT.items():
            batches = batched(
                source_rows(bank / name, part, experiment), labels.SHARD_ROWS
            )
            count = plays = 0
            with (out / name).open("x") as stream:
                for chunk in labels.ordered(pool, engine.grade, batches):
                    for row in chunk:
                        print(
                            json.dumps(row, separators=(",", ":"), allow_nan=False),
                            file=stream,
                        )
                        count += 1
                        plays += len(row["eq"])
                    stream.flush()
                    labels.write_json(
                        out / "progress.json",
                        {"phase": part, "decisions": count, "plays": plays},
                    )
                    if count % 2048 == 0:
                        print(part, count, plays, flush=True)
            hashes[name] = study.digest(out / name)
    totals = verify(bank, manifest, out, hashes, engine, experiment)
    if development(experiment) != (bank, manifest):
        raise ValueError("Changed development bank")
    return {
        "files": hashes,
        "counts": totals,
        "bank_sha256": study.digest(bank / "manifest.json"),
    }


def completed(experiment=protocol.CONTACT02):
    folder, result = protocol.previous("labels", experiment)
    bank, _ = development(experiment)
    study.checked(bank / "manifest.json", result["bank_sha256"])
    for name in DEVELOPMENT.values():
        study.checked(folder / name, result["files"][name])
    return folder, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retry", type=int, default=0)
    args = parser.parse_args()
    bank, manifest = development()
    paths, _, _ = protocol.inputs()
    details = {
        "action": "One shared pass over all legal alternatives on training and validation rows. Check next-roller probabilities, mover equity, counts and parent choices. No test access.",
        "teacher": study.PLAN["teacher"],
        "tools": protocol.FROZEN["artifacts"]["tools"],
        "bank_sha256": study.digest(bank / "manifest.json"),
        "plays": manifest["development_plays"],
        "workers": protocol.LIMIT["label_workers"],
        "shard_size": labels.SHARD_ROWS,
    }
    protocol.run(
        "labels",
        protocol.LIMIT["development_label_minutes"],
        details,
        grade,
        args.retry,
    )
