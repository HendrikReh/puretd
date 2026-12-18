"""Run the Contact 04 paired training review and freeze only passing targets."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import suite02 as protocol
import suite02_labels as teacher
import suite02_review as paired
import suite04 as driver
import suite04_audit as checks
import suite04_targets as targets
import suite_contact as study
import suite_fit_data as data
import suite_labels as labels
import suite_replay as replay

RUN = driver.RUN
RULE = driver.RULE
WORKERS = driver.LIMIT["game_workers"]
BLOCKS = ("block-a.jsonl", "block-b.jsonl")


def simulate(item):
    roots = bytearray()
    scores = [
        paired.trial(item, i, roots, RUN.name) for i in range(RULE["paired_trials"])
    ]
    return (item["game"], item["turn"]), scores[:32], scores[32:], roots


def write_trials(out, sample, deadline):
    with (
        (out / BLOCKS[0]).open("x") as a,
        (out / BLOCKS[1]).open("x") as b,
        (out / "roots.bin").open("xb") as roots,
        ProcessPoolExecutor(max_workers=WORKERS, initializer=paired.init) as pool,
    ):
        jobs = pool.map(simulate, sample, chunksize=1, buffersize=2 * WORKERS)
        for i, (expected, job) in enumerate(zip(sample, jobs, strict=True), 1):
            protocol.remaining(deadline)
            key, first, second, packet = job
            if (
                key != (expected["game"], expected["turn"])
                or len(packet) % replay.ROOT_ROLL.size
            ):
                raise ValueError("Invalid trial order or history")
            for stream, block in ((a, first), (b, second)):
                targets.block_mean(block)
                print(
                    json.dumps([*key, block], allow_nan=False, separators=(",", ":")),
                    file=stream,
                )
            roots.write(packet)
            if i % 64 == 0 or i == len(sample):
                a.flush()
                b.flush()
                labels.write_json(
                    out / "progress.json", {"reviewed": i, "total": len(sample)}
                )
                print(i, "/", len(sample), flush=True)


def read_block(path, sample):
    raw = []
    means = []
    for row, (game, turn, scores) in zip(sample, data.rows(path), strict=True):
        if (game, turn) != (row["game"], row["turn"]):
            raise ValueError("Wrong block identity")
        raw.append(scores)
        means.append(targets.block_mean(scores))
    return raw, means


def evaluate(out, sample):
    first, a = read_block(out / BLOCKS[0], sample)
    second, b = read_block(out / BLOCKS[1], sample)
    result = targets.gate(sample, a, b)
    checks.check_losses(sample, first, second, result)
    return result


def target_inputs(out, sample):
    """Only block A is available to the target builder."""
    _, a = read_block(out / BLOCKS[0], sample)
    mapping = {(row["game"], row["turn"]): v for row, v in zip(sample, a, strict=True)}
    if len(mapping) != len(sample):
        raise ValueError("Duplicate training row")
    return mapping


def manifest(graded, files, digest):
    return {
        "protocol_sha256": driver.SHA,
        "arms": list(targets.ARMS),
        "bank_sha256": graded["bank_sha256"],
        "train_sha256": graded["files"]["train.jsonl"],
        "selected_sha256": files["selected.jsonl"],
        "target_block_sha256": files[BLOCKS[0]],
        "targets_sha256": digest,
        "rank_weight": 1,
        "shuffle_sha256": driver.FIT["shuffle_sha256"],
        "rows": graded["counts"]["train"],
        "plays": graded["counts"]["shortlist"],
        "layout": "Training label order. identity=[game,turn]. indices index full labels, -1 for padding. parent is a shortlist index. targets axes are row, arm, shortlisted move. Use original five probability labels and predicted logits.",
    }


def freeze(out, sample, graded, train, files):
    first = target_inputs(out, sample)
    payload = targets.bank(train, first)
    dest = out / "training"
    dest.mkdir(mode=0o700)
    path = dest / "targets.npz"
    with path.open("xb") as stream:
        np.savez(stream, **payload)
    with np.load(path, allow_pickle=False) as bank:
        checks.check_bank(bank, train, first, graded["counts"]["shortlist"])
    info = manifest(graded, files, study.digest(path))
    labels.write_json(dest / "manifest.json", info)
    for name in ("targets.npz", "manifest.json"):
        (dest / name).chmod(0o400)
    return {**info, "manifest_sha256": study.digest(dest / "manifest.json")}


def check_sample(train, eligible, sample):
    if (eligible, sample) != checks.independent_sample(train):
        raise ValueError("Eligibility or ordering changed")
    pairs = len(sample) * paired.TRIALS
    if (
        not sample
        or len(sample) != min(eligible, RULE["maximum_changes"])
        or pairs > RULE["max_paired_trials"]
        or 2 * pairs > RULE["max_trial_plays"]
    ):
        raise ValueError("Empty or over-budget review")
    return pairs


def run(out, deadline):
    folder, graded = teacher.completed(RUN)
    bank, split = teacher.development(RUN)
    previous = paired.guard(folder, bank, split)
    train = folder / "train.jsonl"
    eligible, sample = paired.choose(data.rows(train), RUN)
    pairs = check_sample(train, eligible, sample)
    selected = labels.write_rows(out / "selected.jsonl", sample)
    (out / "selected.jsonl").chmod(0o400)
    print("Frozen", len(sample), "of", eligible, selected, flush=True)
    write_trials(out, sample, deadline)
    study.checked(out / "selected.jsonl", selected)
    if list(data.rows(out / "selected.jsonl")) != sample:
        raise ValueError("Wrong review observations")
    files = {"selected.jsonl": selected}
    for name in (*BLOCKS, "roots.bin"):
        (out / name).chmod(0o400)
        files[name] = study.digest(out / name)
    roots = (out / "roots.bin").stat().st_size // replay.ROOT_ROLL.size
    if not roots or teacher.completed(RUN) != (folder, graded):
        raise ValueError("Incomplete history or changed labels")
    report = {
        **evaluate(out, sample),
        "files": files,
        "labels": graded["files"],
        "eligible": eligible,
        "reviewed": len(sample),
        "reviewed_by_slot": dict(Counter(str(row["slot"]) for row in sample)),
        "paired_trials": pairs,
        "trial_plays": 2 * pairs,
        "roll_records": roots,
        "raw_heldout_and_validation_recurrences": paired.recurrences(
            out / "roots.bin", previous
        ),
    }
    protocol.remaining(deadline)
    if report["advance"]:
        report["training"] = freeze(out, sample, graded, train, files)
    for name, digest in files.items():
        study.checked(out / name, digest)
    if teacher.completed(RUN) != (folder, graded):
        raise ValueError("Changed development labels")
    print(
        "Pre-training decision", report["advance"], report["log_loss_nats"], flush=True
    )
    return report


def audit():
    driver.validate()
    receipts = {}
    for phase in driver.PHASES:
        out, details, receipts[phase] = checks.receipt(phase)
    _, split = teacher.development(RUN)
    driver.check_split(split)
    folder, graded = teacher.completed(RUN)
    review = receipts["review"]
    result = review["results"]
    if (
        graded != receipts["labels"]["results"]
        or receipts["splits"]["results"]
        != {**split, "manifest_sha256": graded["bank_sha256"]}
        or details["bank"] != graded["bank_sha256"]
        or details["labels"] != graded["files"]
        or result["labels"] != graded["files"]
        or set(result["files"]) != {"selected.jsonl", *BLOCKS, "roots.bin"}
    ):
        raise ValueError("Mismatched predecessor")
    for name, digest in result["files"].items():
        study.checked(out / name, digest)
    train = folder / "train.jsonl"
    sample = list(data.rows(out / "selected.jsonl"))
    pairs = check_sample(train, result["eligible"], sample)
    decision = evaluate(out, sample)
    if (
        any(result[k] != v for k, v in decision.items())
        or result["reviewed"] != len(sample)
        or result["paired_trials"] != pairs
        or result["trial_plays"] != pairs * 2
        or result["roll_records"] * replay.ROOT_ROLL.size
        != (out / "roots.bin").stat().st_size
        or result["reviewed_by_slot"]
        != dict(Counter(str(row["slot"]) for row in sample))
        or review["decision"] != ("continue" if decision["advance"] else "stop")
    ):
        raise ValueError("Changed paired review")
    dest = out / "training"
    if decision["advance"]:
        expected = result["training"]
        path = study.checked(dest / "targets.npz", expected["targets_sha256"])
        info = study.load(dest / "manifest.json", expected["manifest_sha256"])
        if (
            info != manifest(graded, result["files"], expected["targets_sha256"])
            or {**info, "manifest_sha256": expected["manifest_sha256"]} != expected
        ):
            raise ValueError("Target manifest changed")
        with np.load(path, allow_pickle=False) as bank:
            checks.check_bank(
                bank, train, target_inputs(out, sample), graded["counts"]["shortlist"]
            )
    elif dest.exists() or "training" in result:
        raise ValueError("Stopped review cannot supply training targets")
    return {"protocol_sha256": driver.SHA, "owner": RUN.owner, **receipts}
