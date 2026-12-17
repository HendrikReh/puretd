"""Generate one auditable development label bank for the two contact experiments."""

import argparse
import json
import math
import os
import platform
import signal
import subprocess
import sys
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from itertools import batched, islice
from pathlib import Path

import suite_contact as study
import suite_queue
from suite_label_engines import Engines, commands

RUN = study.PLAN["runs"]["development_labels"]
LIMITS = study.PLAN["limits"]
REVIEW = study.REVIEW
WORKERS = study.PLAN["teacher"]["workers"]
SHARD_ROWS = 128
SOURCES = (
    "suite_labels.py",
    "suite_label_engines.py",
    "suite_teacher.py",
    "suite_contact_review.rs",
    "build_suite_labels.sh",
    "suite_contact.py",
    "suite_queue.py",
)
ARTIFACTS = (
    "gnubg_stage12.py",
    "stage124_expert.py",
    "stage12_lab",
    "suite_contact_review",
)
SPLITS = {"train": "training", "valid": "validation"}


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def write_rows(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("x") as stream:
        for row in rows:
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=stream)
    tmp.rename(path)
    return study.digest(path)


def inputs(paths):
    study.checked(study.SUITE / "suite-contact-01.json", study.PLAN_SHA256)
    study.checked(
        study.SUITE / study.PLAN["split"]["receipt"], study.PLAN["split"]["sha256"]
    )
    built = paths["tools"]
    receipt = {
        name: digest
        for digest, name in (
            line.split() for line in (built / "build.sha256").read_text().splitlines()
        )
    }
    if set(receipt) != set(ARTIFACTS):
        raise ValueError("Unexpected engine build receipt")
    for name, digest in receipt.items():
        study.checked(built / name, digest)
    src = Path(__file__).resolve().parent
    sources = {name: study.digest(src / name) for name in SOURCES}
    study.checked(
        built / "neondojo/crates/neongammon-engine/examples/suite_contact_review.rs",
        sources["suite_contact_review.rs"],
    )
    budget = study.preflight(**{k: v for k, v in paths.items() if k != "tools"})
    return {
        "build": receipt,
        "sources": sources,
        "budget": budget,
        "shard_rows": SHARD_ROWS,
        "thread_limits": {
            "OMP_NUM_THREADS": 1,
            "VECLIB_MAXIMUM_THREADS": 1,
            "RAYON_NUM_THREADS": 1,
        },
        "commands": {k: list(map(str, v)) for k, v in commands(paths).items()},
        "bank_manifest": study.SPLIT["manifest_sha256"],
        "protocol_sha256": study.PLAN_SHA256,
        "protocol": study.PLAN,
    }


def make_plan(paths, owner, out):
    if out.exists():
        raise FileExistsError(out)
    checked = inputs(paths)
    opening = Engines(paths, time.monotonic() + 120).smoke()
    plan = {
        "run_id": RUN,
        "owner": owner,
        "paths": {k: str(v) for k, v in paths.items()},
        "inputs": checked,
        "smoke": opening,
        "python": platform.python_version(),
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=study.ROOT, text=True
        ).strip(),
        "command": [
            sys.executable,
            "-Bu",
            str(Path(__file__).resolve()),
            "run",
            "--out",
            str(out),
        ],
        "stop": "No fitting. Stop on any mismatch, invalid or missing grade, empty confirmed slot or shared time cap.",
    }
    out.mkdir(mode=0o700, parents=True)
    write_json(out / "plan.json", plan)
    print(
        json.dumps(
            {
                "plan": str(out / "plan.json"),
                "sha256": study.digest(out / "plan.json"),
                "smoke": opening,
                "budget": checked["budget"],
            },
            indent=2,
        )
    )


def reserved(out):
    path, digest = suite_queue.reference(out / "plan.json")
    plan = study.load(Path(path), digest)
    active = suite_queue.status()["active"]
    if (
        not active
        or plan["run_id"] != RUN
        or active["run_id"] != RUN
        or active["owner"] != plan["owner"]
        or active["plan"] != path
        or active["plan_sha256"] != digest
    ):
        raise ValueError("No matching active label reservation")
    return plan, digest


def ordered(pool, function, batches):
    """Keep at most six shards in flight and emit in input order."""
    batches = iter(batches)
    pending = deque(pool.submit(function, batch) for batch in islice(batches, WORKERS))
    while pending:
        yield pending.popleft().result()
        batch = next(batches, None)
        if batch is not None:
            pending.append(pool.submit(function, batch))


def eligible(row):
    gap = (max(row["eq"]) - row["eq"][row["parent"]]) * 1000
    return (
        row["slot"] in REVIEW["slots"]
        and REVIEW["min_meq"] <= gap < REVIEW["exclude_from_meq"]
    )


def shortlist(row, weights):
    order = study.training_indices(row)
    result = {k: v for k, v in row.items() if k != "original_probabilities"}
    for field in ("eq", "teacher", "candidates"):
        result[field] = [row[field][i] for i in order]
    result.update(parent=order.index(row["parent"]), indices=order, weights=weights)
    return result


class Job:
    def __init__(self, out, paths, start, plan_hash):
        self.out, self.paths = out, paths
        self.start, self.plan_hash = start, plan_hash
        self.engines = Engines(paths, start + 60 * LIMITS["shared_minutes"])
        self.counts = Counter()
        self.shards = {}
        self.slots = {
            str(s): {"eligible": 0, "reviewed": 0, "confirmed": 0}
            for s in REVIEW["slots"]
        }

    def progress(self, stage):
        self.engines.remaining()
        if reserved(self.out)[1] != self.plan_hash:
            raise ValueError("Reservation changed")
        state = {
            "stage": stage,
            "elapsed_seconds": round(time.monotonic() - self.start, 2),
            "counts": dict(self.counts),
            "slots": self.slots,
            "pid": os.getpid(),
        }
        write_json(self.out / "progress.json", state)
        print(json.dumps(state), flush=True)

    def label_split(self, split):
        source = self.paths["bank"] / study.PLAN["split"][SPLITS[split]]
        expected = study.SPLIT["partitions"][split]
        with source.open("rb") as stream:
            for i, rows in enumerate(
                ordered(self.pool, self.engines.grade, batched(stream, SHARD_ROWS))
            ):
                name = f"shards/{split}-{i:04d}.jsonl"
                self.shards[name] = write_rows(self.out / name, rows)
                for row in rows:
                    n = len(row["eq"])
                    self.counts[split] += 1
                    self.counts[split + "_plays"] += n
                    self.counts["roundoff_plays"] += len(
                        row.get("original_probabilities", {})
                    )
                    if row["exact"]:
                        self.counts["exact_plays"] += n
                    else:
                        self.counts["teacher_nonterminal"] += n
                        if split == "train":
                            self.counts["trainable_decisions"] += 1
                            self.counts["train_shortlist_plays"] += len(
                                study.training_indices(row)
                            )
                            if eligible(row):
                                self.slots[str(row["slot"])]["eligible"] += 1
                        else:
                            self.counts["validation_nonterminal"] += 1
                self.progress(split)
        if (
            self.counts[split] != expected["retained"]
            or self.counts[split + "_plays"] != expected["legal_alternatives"]
        ):
            raise ValueError(f"Incomplete {split} population")

    def read_rows(self, split):
        for name, digest in self.shards.items():
            if name.startswith(f"shards/{split}-"):
                with study.checked(self.out / name, digest).open("rb") as stream:
                    for line in stream:
                        row = json.loads(line)
                        if split != "train" or not row["exact"]:
                            yield row

    def review(self, rows):
        sample = list(study.review_sample(rows))
        lookup = {(row["game"], row["turn"]): row["candidates"] for row in rows}

        def requests():
            for item in sample:
                boards = lookup[item.game, item.turn]
                yield {
                    "expert": boards[item.expert],
                    "parent": boards[item.parent],
                    "seeds": list(item.seeds),
                }

        results = {}
        with (self.out / "reviews.jsonl").open("x") as file:
            grades = ordered(self.pool, self.engines.review, batched(requests(), 4))
            for items, batch in zip(batched(sample, 4), grades, strict=True):
                for item, blocks in zip(items, batch, strict=True):
                    hit = study.confirmed(item, blocks)
                    results[item] = blocks
                    stats = self.slots[str(item.slot)]
                    stats["reviewed"] += 1
                    stats["confirmed"] += int(hit)
                    self.counts["review_trial_plays"] += (
                        2 * len(blocks) * REVIEW["trials_per_block"]
                    )
                    print(
                        json.dumps(
                            dict(
                                vars(item),
                                seeds=list(item.seeds),
                                blocks=blocks,
                                confirmed=hit,
                            ),
                            allow_nan=False,
                        ),
                        file=file,
                    )
                file.flush()
                self.progress("review")
        return study.ranking_weights(rows, results)

    def generate(self, pool):
        self.pool = pool
        for split in SPLITS:
            self.label_split(split)
        for key in (
            "teacher_nonterminal",
            "exact_plays",
            "trainable_decisions",
            "train_shortlist_plays",
            "validation_nonterminal",
        ):
            if self.counts[key] != LIMITS[key]:
                raise ValueError(f"Wrong {key} count")
        train = list(self.read_rows("train"))
        weights = self.review(train)
        sums = {arm: math.fsum(values) for arm, values in weights.items()}
        if self.counts["review_trial_plays"] > LIMITS["review_trial_plays_max"] or any(
            abs(total - len(train)) > 1e-7 for total in sums.values()
        ):
            raise ValueError("Review or ranking budget mismatch")
        self.progress("publish")
        train_sha = write_rows(
            self.out / "train.jsonl",
            (
                shortlist(row, {arm: values[i] for arm, values in weights.items()})
                for i, row in enumerate(train)
            ),
        )
        valid_sha = write_rows(self.out / "valid.jsonl", self.read_rows("valid"))
        return {
            "plan_sha256": self.plan_hash,
            "shards": self.shards,
            "counts": dict(self.counts),
            "slots": self.slots,
            "weight_sums": sums,
            "files": {
                "train.jsonl": train_sha,
                "valid.jsonl": valid_sha,
                "reviews.jsonl": study.digest(self.out / "reviews.jsonl"),
            },
        }


def interrupt(signum, _frame):
    raise InterruptedError(f"Received signal {signum}")


def run(out):
    plan, digest = reserved(out)
    # Exclusive claim before launching subprocesses or taking ownership of finish.
    (out / "shards").mkdir()
    start = time.monotonic()
    report = {"run_id": RUN, "plan_sha256": digest, "decision": "stop"}
    try:
        paths = {name: Path(path) for name, path in plan["paths"].items()}
        if (
            inputs(paths) != plan["inputs"]
            or plan["python"] != platform.python_version()
        ):
            raise ValueError("Reserved inputs changed")
        job = Job(out, paths, start, digest)
        job.progress("start")
        # No worker may still be running when the queue is released.
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            manifest = job.generate(pool)
        if inputs(paths) != plan["inputs"]:
            raise ValueError("Inputs changed during labeling")
        job.progress("complete")
        write_json(out / "manifest.json", manifest)
        report.update(
            decision="continue", manifest_sha256=study.digest(out / "manifest.json")
        )
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        progress = out / "progress.json"
        if progress.exists():
            report["last_progress"] = json.loads(progress.read_bytes())
        report["seconds"] = round(time.monotonic() - start, 2)
        path = out / "report.json"
        write_json(path, report)
        print(
            json.dumps(
                suite_queue.update(
                    argparse.Namespace(
                        command="finish",
                        run_id=RUN,
                        owner=plan["owner"],
                        decision=report["decision"],
                        report=path,
                    )
                )
            ),
            flush=True,
        )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("plan")
    launch = sub.add_parser("run")
    for cmd in (plan, launch):
        cmd.add_argument("--out", type=Path, default=study.ROOT / "logs" / RUN)
    plan.add_argument("--owner", required=True, type=suite_queue.label)
    plan.add_argument("--bank", type=Path, default=study.ROOT / study.SPLIT["bank"])
    for name in ("tools", "dojo-data", "gnubg", "gnubg-data"):
        plan.add_argument("--" + name, required=True, type=Path)
    args = vars(parser.parse_args())
    out = args.pop("out").resolve()
    if args.pop("action") == "plan":
        owner = args.pop("owner")
        make_plan({k: v.resolve(strict=True) for k, v in args.items()}, owner, out)
    else:
        signal.signal(signal.SIGTERM, interrupt)
        run(out)


if __name__ == "__main__":
    main()
