"""Cross-check contact screening with same-root referee contrasts and actual trajectories."""

import json
import math
import tempfile
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

import numpy as np
import suite_contact as study
import suite_eval_stats as stats
import suite_evaluate as evaluation
import suite_fit_data as data
import suite_label_engines as engines
import suite_labels as labels
import suite_queue as queue
import suite_replay as replay

REPLAY = study.ROOT / "logs/suite-contact-replay-01"
GROUPS = {
    "all": range(24),
    "ordinary": range(1, 17),
    "race": (0,),
    "special": range(17, 24),
    "slot1": (1,),
}
REFS = ("gnubg", "tachi")


def matched_contrasts(primary, secondary, games, resamples=stats.BOOTSTRAPS):
    """The best-move term cancels in each within-referee PR difference."""
    gaps = []
    for g, t in zip(primary, secondary, strict=True):
        if any(g[k] != t[k] for k in ("game", "turn", "slot", "picks")):
            raise ValueError("Unmatched judges")
        gaps.append({**g, "eq": [b - a for a, b in zip(g["eq"], t["eq"], strict=True)]})
    estimates = stats.paired_pr(gaps, games, resamples)
    return {
        group: {arm: values[arm + "-parent"] for arm in replay.ARMS}
        for group, values in estimates.items()
    }


def sealed_contrasts():
    grades = {}
    for task in REFS:
        folder = replay.FROZEN / task
        result = evaluation.completed(folder, task)["results"]
        path = study.checked(folder / "grades.jsonl", result["grades_sha256"])
        grades[task] = list(data.rows(path))
    full = grades["gnubg"]
    return matched_contrasts(
        [full[i] for i in stats.sample_indices(full)],
        grades["tachi"],
        evaluation.TEST["games"],
    )


def request_key(row):
    # Score identical changes once across arms. Preserve multiplicity in statistics.
    return tuple(tuple(row[k]) for k in ("board", "dice", "candidate", "parent"))


def encode(items):
    return b"".join(
        (json.dumps(item, separators=(",", ":")) + "\n").encode() for item in items
    )


def gnu_value(board, grade, check):
    terminal = engines.terminal(board)
    if terminal is not None:
        if grade is not None:
            raise ValueError("Unexpected terminal grade")
        return terminal
    if grade is None or len(grade) != 6 or not all(map(math.isfinite, grade)):
        raise ValueError("Missing or invalid GNUbg grade")
    mover = -grade[5]
    check(grade[:5], mover)
    return mover


def grade(engine, batch):
    requests, selected = [], []
    legal = engine.execute("legal", encode(batch)).stdout.splitlines()
    for i, (row, line) in enumerate(zip(batch, legal, strict=True)):
        result = json.loads(line)
        plays = result["candidates"]
        choices = [row["candidate"], row["parent"]]
        if (
            result["slot"] != row["slot"]
            or len(plays) != row["n"]
            or choices[0] == choices[1]
            or any(b not in plays for b in choices)
        ):
            raise ValueError("Root, slot, legal count or chosen move mismatch")
        requests.append([row["board"], row["dice"], plays, 0])
        selected.append({"game": i, "turn": row["turn"], "candidates": choices})
    tachi = engine.execute("tachi", encode(requests)).stdout.splitlines()
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        (folder / "rows.jsonl").write_bytes(encode(selected))
        engine.execute("teacher", cwd=folder)
        gnubg = (folder / "graded.jsonl").read_bytes().splitlines()
    scored = []
    for query, row, g, t in zip(requests, selected, gnubg, tachi, strict=True):
        idx, turn, grades = json.loads(g)
        plays, values = query[2], json.loads(t)
        if (
            (idx, turn) != (row["game"], row["turn"])
            or len(values) != len(plays)
            or not all(math.isfinite(x) and abs(x) <= 3.000001 for x in values)
        ):
            raise ValueError("Incomplete or reordered evaluation")
        a, b = row["candidates"]
        x, y = (
            gnu_value(board, grade, engine.check_probs)
            for board, grade in zip((a, b), grades, strict=True)
        )
        scored.append([x - y, values[plays.index(a)] - values[plays.index(b)]])
    return scored


def aggregate(rows, counts, pairs):
    """Local equity contrasts sum within a leg. Never interpret them as game outcomes."""
    sums = {arm: np.zeros((pairs, 24, len(REFS))) for arm in replay.ARMS}
    seen = set()
    changed = {arm: np.zeros(24, dtype=int) for arm in replay.ARMS}
    for r in rows:
        arm, pid, leg, turn, slot = (
            r[k] for k in ("arm", "pair", "leg", "turn", "slot")
        )
        identity = arm, pid, leg, turn
        if (
            identity in seen
            or pid not in range(pairs)
            or slot not in range(24)
            or leg not in (0, 1)
        ):
            raise ValueError("Duplicate or unknown game turn")
        seen.add(identity)
        changed[arm][slot] += 1
        sums[arm][pid, slot] += np.array([r[k] for k in REFS]) / 2
    results = {}
    for arm in replay.ARMS:
        sample = np.array(counts[arm])
        if not np.array_equal(sample[:, 2], changed[arm]):
            raise ValueError("Missing changed decisions")
        results[arm] = {}
        for name, slots in GROUPS.items():
            n, m, c = sample[list(slots)].sum(axis=0).tolist()
            estimates = sums[arm][:, list(slots)].sum(axis=1)
            results[arm][name] = {
                "turns": n,
                "choices": m,
                "changes": c,
                **{
                    ref: stats.strength(v)
                    for ref, v in zip(REFS, estimates.T, strict=True)
                },
            }
    return results


def previous():
    item = next(r for r in queue.status()["history"] if r["run_id"] == REPLAY.name)
    if (
        item["owner"] != replay.OWNER
        or not item["finished_utc"]
        or Path(item["report"]) != REPLAY / "report.json"
    ):
        raise ValueError("Missing replay")
    report = study.load(REPLAY / "report.json", item["report_sha256"])
    plan = study.load(REPLAY / "plan.json", item["plan_sha256"])
    if (
        plan["freeze_sha256"] != replay.SHA
        or item["plan_sha256"] != report["plan_sha256"]
    ):
        raise ValueError("Wrong replay receipt")
    for name, digest in report["sha256"].items():
        study.checked(REPLAY / name, digest)
    return report


def diagnose(out, deadline):
    spec = study.load(replay.FROZEN / "freeze.json", replay.SHA)
    paths, tachi, home = evaluation.verify_inputs(replay.FROZEN, spec)
    prior = previous()
    counts = {arm: prior["results"][arm]["counts"] for arm in replay.ARMS}
    result = grade_changes(out, deadline, paths, tachi, home, REPLAY, counts)
    return {**result, "matched_pr_gap": sealed_contrasts()}


def grade_changes(out, deadline, paths, tachi, home, folder, counts):
    """Compare only the changes on the supplied game paths, without checker tests."""
    engine = engines.Engines(paths, deadline)
    engine.commands["tachi"] = [tachi]
    engine.env["BGBLITZ_HOME"] = str(home)
    rows = list(data.rows(folder / "changes.jsonl"))
    unique = {request_key(row): row for row in rows}
    keys = list(unique)
    scores = []

    def shard(batch):
        return grade(engine, batch)

    with ThreadPoolExecutor(max_workers=labels.WORKERS) as pool:
        for chunk in labels.ordered(
            pool, shard, batched(unique.values(), labels.SHARD_ROWS)
        ):
            scores.extend(chunk)
            print(len(scores), "/", len(keys), flush=True)
    by_key = dict(zip(keys, scores, strict=True))
    for row in rows:
        row.update(zip(REFS, by_key[request_key(row)], strict=True))
    labels.write_rows(out / "contrasts.jsonl", rows)
    return {
        "unique": len(keys),
        "paths": aggregate(rows, counts, replay.PAIRS),
    }


if __name__ == "__main__":
    prior = previous()
    folder = study.ROOT / "logs/suite-contact-diagnosis-01"
    folder.mkdir(mode=0o700)
    replay.reserved(
        folder,
        {
            "hypothesis": "The contact gain is sensitive to the referee and the actual positions visited. Check both without changing any selection.",
            "replay_sha256": study.digest(REPLAY / "report.json"),
            "changes_sha256": prior["sha256"]["changes.jsonl"],
            "sources": {
                name: study.digest(study.ROOT / "tools" / name)
                for name in ("suite_diagnose.py", "suite_replay.py")
            },
            "referees": "Frozen GNUbg native 2 (both selected moves) and TachiAI BGBlitz 2 (complete legal list). No cube.",
            "sample": "All full-policy changes vs parent in both 5000-pair archives. Unchanged choices score zero.",
            "estimates": "Mover gains in mEq per game, paired 95% normal intervals. Also matched TachiAI minus GNUbg differences in candidate-parent PR using frozen game bootstrap.",
            "groups": list(GROUPS),
            "workers": labels.WORKERS,
        },
        diagnose,
    )
