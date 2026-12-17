"""Confirm training-only alternatives with common dice and full parent play."""

import argparse
import hashlib
import json
import math
import random
import statistics
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import suite02 as protocol
import suite02_history as history
import suite02_labels as teacher
import suite_contact as study
import suite_continuation as continuation
import suite_fit_data as data
import suite_labels as labels
import suite_replay as replay
import suite_splits as split

from backgammon_engine import is_race, switch_turn

REVIEW = protocol.PLAN["review"]
TRIALS = REVIEW["paired_trials"]


def choose(rows, experiment=protocol.CONTACT02):
    rule = experiment.plan["review"]
    eligible = []
    seen = set()
    config = protocol.PART["train"]
    for row in rows:
        game, turn = row["game"], row["turn"]
        if (
            not config["first"] <= game < config["first"] + config["games"]
            or (game, turn) in seen
            or row["slot"] not in range(1, 17)
            or row["exact"]
        ):
            raise ValueError("Invalid training decision")
        seen.add((game, turn))
        best = study.training_indices(row)[0]
        parent = row["parent"]
        gap = 1000 * (row["eq"][best] - row["eq"][parent])
        if gap >= rule["gap_mEq_inclusive"]:
            order = hashlib.sha256(
                f"{experiment.name}/review/{game}/{turn}".encode("ascii")
            ).digest()
            eligible.append(
                (
                    order,
                    {
                        "game": game,
                        "turn": turn,
                        "slot": row["slot"],
                        "player": row["player"],
                        "teacher": row["candidates"][best],
                        "parent": row["candidates"][parent],
                        "gap_mEq": gap,
                    },
                )
            )
    return len(eligible), [
        item for _, item in sorted(eligible)[: rule["maximum_changes"]]
    ]


def seed(item, trial, namespace=protocol.CONTACT02.name):
    text = f"{namespace}/rollout/{item['game']}/{item['turn']}/{trial}"
    return int.from_bytes(hashlib.sha256(text.encode("ascii")).digest(), "little")


def confirm(scores):
    if len(scores) != TRIALS or not all(math.isfinite(x) for x in scores):
        raise ValueError("Incomplete paired review")
    mean = 1000 * statistics.fmean(scores)
    se = 1000 * statistics.stdev(scores) / math.sqrt(TRIALS)
    return {
        "mean_mEq": mean,
        "se_mEq": se,
        "confirmed": mean >= REVIEW["min_gain_mEq"]
        and mean > REVIEW["min_se_exclusive"] * se,
    }


def weights(size, count, rule=REVIEW):
    if not rule["min_confirmed"] <= count <= rule["maximum_changes"] or count >= size:
        raise ValueError("Insufficient or invalid confirmed subset")
    mass = rule["confirmed_ranking_share"]
    result = {True: mass * size / count, False: (1 - mass) * size / (size - count)}
    if max(result.values()) > rule.get("individual_weight_limit", 9.6):
        raise ValueError("Individual weight cap exceeded")
    return result


def init():
    global parent, reference
    from c_api.puretd_py import Engine

    parent = Engine(str(protocol.PARENT), backend="neon")
    reference = Engine(str(protocol.REF), backend="neon")


def trial(item, number, roots, namespace=protocol.CONTACT02.name):
    mover = item["player"]
    rng = random.Random(seed(item, number, namespace))
    states = [continuation.after(item[k], mover) for k in ("teacher", "parent")]
    luck = 0.0
    for _ in range(1024):
        a, b = states
        if a.turn == b.turn and a.points == b.points and a.bar == b.bar:
            return -luck
        if a.is_game_over() and b.is_game_over():
            return (
                sum(
                    sign * s.game_result() * (1 if s.winner() == mover else -1)
                    for sign, s in ((1, a), (-1, b))
                )
                - luck
            )
        dice = rng.randint(1, 6), rng.randint(1, 6)
        for i, state in enumerate(states):
            if state.is_game_over():
                continue
            roots.extend(replay.ROOT_ROLL.pack(*replay.view(state, state.turn), *dice))
            sign = (1 if i == 0 else -1) * (1 if state.turn == mover else -1)
            luck += sign * replay.correction(reference.dice_values(state), dice)
            _, successor, _ = parent.best_move(state, dice)
            states[i] = switch_turn(state) if successor is None else successor
    raise ValueError("Unfinished comparison")


def evaluate(item, *, namespace=protocol.CONTACT02.name):
    roots = bytearray()
    scores = [trial(item, i, roots, namespace) for i in range(TRIALS)]
    return {**item, "scores": scores, **confirm(scores)}, roots


def guard(folder, bank, manifest):
    """Check all training choices against the development exclusions again."""
    previous = set(
        history.keys(
            study.checked(bank.parent / "earlier.bin", manifest["earlier_sha256"])
        )
    )
    blocked = set(
        history.keys(
            study.checked(bank.parent / "blocked.bin", manifest["blocked_sha256"])
        )
    )
    for row in data.rows(folder / "train.jsonl"):
        ids = {split.key(row["board"]), *map(split.key, row["candidates"])}
        if ids & previous or ids & blocked:
            raise ValueError("Protected review root or successor")
    return previous


def recurrences(path, previous):
    counts = Counter()
    for row in history.games.historical_rolls(path):
        board = row["board"]
        if split.key(board) in previous:
            phase = "pure_race" if is_race(continuation.after(board, 0)) else "contact"
            counts[phase] += 1
    return dict(counts)


def review(out, deadline, experiment=protocol.CONTACT02):
    rule = experiment.plan["review"]
    protocol.inputs()
    folder, result = teacher.completed(experiment)
    bank, manifest = teacher.development(experiment)
    previous = guard(folder, bank, manifest)
    eligible, sample = choose(data.rows(folder / "train.jsonl"), experiment)
    total = len(sample) * TRIALS * 2
    if eligible < rule["min_confirmed"]:
        return {
            "advance": False,
            "eligible": eligible,
            "reviewed": 0,
            "confirmed": 0,
            "trial_plays": 0,
            "reason": "Too few eligible decisions to meet the weight cap.",
        }
    if (
        len(sample) != min(eligible, rule["maximum_changes"])
        or total > rule["max_trial_plays"]
    ):
        raise ValueError("Outside review budget")
    selected = labels.write_rows(out / "selected.jsonl", sample)
    print("Selected", len(sample), "of", eligible, flush=True)
    by_slot = Counter()
    reviewed = Counter()
    with (
        (out / "reviews.jsonl").open("x") as stream,
        (out / "roots.bin").open("xb") as roots,
        ProcessPoolExecutor(
            max_workers=protocol.LIMIT["game_workers"], initializer=init
        ) as pool,
    ):
        results = pool.map(
            partial(evaluate, namespace=experiment.name),
            sample,
            chunksize=1,
            buffersize=2 * protocol.LIMIT["game_workers"],
        )
        for i, (expected, (row, packet)) in enumerate(
            zip(sample, results, strict=True), 1
        ):
            protocol.remaining(deadline)
            if row != {**expected, "scores": row["scores"], **confirm(row["scores"])}:
                raise ValueError("Misaligned review or statistics")
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=stream)
            roots.write(packet)
            reviewed[row["slot"]] += 1
            by_slot[row["slot"]] += int(row["confirmed"])
            if i % 64 == 0 or i == len(sample):
                stream.flush()
                labels.write_json(
                    out / "progress.json",
                    {
                        "reviewed": i,
                        "total": len(sample),
                        "confirmed": sum(by_slot.values()),
                    },
                )
                print(i, len(sample), sum(by_slot.values()), flush=True)
    count = sum(by_slot.values())
    if teacher.completed(experiment) != (folder, result):
        raise ValueError("Changed labels")
    report = {
        "advance": count >= rule["min_confirmed"],
        "eligible": eligible,
        "reviewed": len(sample),
        "confirmed": count,
        "reviewed_by_slot": dict(reviewed),
        "confirmed_by_slot": dict(by_slot),
        "trial_plays": total,
        "files": {
            "reviews.jsonl": study.digest(out / "reviews.jsonl"),
            "selected.jsonl": selected,
            "roots.bin": study.digest(out / "roots.bin"),
        },
        "labels": result["files"],
        "raw_heldout_and_validation_recurrences": recurrences(
            out / "roots.bin", previous
        ),
    }
    if report["advance"]:
        size = protocol.PART["train"]["decisions"]
        w = weights(size, count, rule)
        report["targeted"] = {
            "confirmed": w[True],
            "other": w[False],
            "sum": count * w[True] + (size - count) * w[False],
            "effective_size": size**2
            / (count * w[True] ** 2 + (size - count) * w[False] ** 2),
        }
    else:
        report["reason"] = (
            "Fewer training decisions confirmed than the preregistered minimum. Keep the parent and test seal."
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retry", type=int, default=0)
    args = parser.parse_args()
    folder, result = teacher.completed()
    details = {
        "action": "Commit the sample before playing. Compare the GNUbg winner against the parent with 64 independent paired continuations. Raw parent on both sides, every post-choice roll corrected by 4L, no opening, cube or table.",
        "stop_below": REVIEW["min_confirmed"],
        "units": "Millequity per training choice. Paired sample SE over trials.",
        "labels": result["files"],
        "bank": result["bank_sha256"],
        "workers": protocol.LIMIT["game_workers"],
        "seed": "SHA256 little-endian of ASCII suite-contact-02/rollout/{game}/{turn}/{trial}",
    }
    protocol.run(
        "review", protocol.LIMIT["review_minutes"], details, review, args.retry
    )
