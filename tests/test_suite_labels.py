"""Exercise label and reservation boundaries without accessing the private bank."""

import argparse
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    import suite_label_engines as engines
    import suite_labels as driver
finally:
    sys.path.pop(0)


def test_native_equity_is_reversed_once_and_original_values_are_audited():
    row = {"game": 1, "turn": 0, "slot": 8, "candidates": [[0, 1], [0, 2]]}
    choice = {"picks": [1], "slot": 8}
    first = [0.4, 0, 0, 0, 0, -0.2]
    second = [1.0000001, 0, 0, 0, 0, 1]

    def check(values, reference):
        assert reference == pytest.approx(1 - 2 * values[0])
        return [min(values[0], 1), *values[1:]]

    graded = engines.label(row, choice, [1, 0, [first, second]], check)
    assert graded["eq"] == [0.2, -1]
    assert graded["teacher"][1][0] == 1
    assert graded["original_probabilities"] == {1: second[:5]}
    for bad in (
        [2, 0, [first, second]],
        [1, 0, [first]],
        [1, 0, [None, first]],
        [1, 0, [[float("nan")] * 6, first]],
    ):
        with pytest.raises(ValueError):
            engines.label(row, choice, bad, check)
    with pytest.raises(ValueError, match="order"):
        engines.label(
            {**row, "candidates": row["candidates"][::-1]}, choice, [1, 0, []], check
        )


def test_exact_payouts_and_parent_precedence():
    single = [0] + [0] * 22 + [-14, 0, 0]
    gammon = [0] + [0] * 22 + [-15, 0, 0]
    bg = [1] + single[1:]
    assert list(map(engines.terminal, [single, gammon, bg, [0, -1] + single[2:]])) == [
        1,
        2,
        3,
        3,
    ]
    row = {"game": 1, "turn": 0, "slot": 13, "candidates": [gammon, single, bg]}
    grades = [1, 0, [None] * 3]
    result = engines.label(row, {"slot": 13, "picks": [2]}, grades, None)
    assert result["eq"] == [2, 1, 3]
    assert result["teacher"][2] == [0, 0, 0, 1, 1]
    with pytest.raises(ValueError, match="terminal"):
        engines.label(row, {"slot": 13, "picks": [0]}, grades, None)


def test_shortlist_preserves_parent_and_correct_alignment():
    row = {
        "parent": 4,
        "eq": [0, 3, 2, 1, -1],
        "candidates": list("abcde"),
        "teacher": list("ABCDE"),
    }
    item = driver.shortlist(row, {"broad": 1, "targeted": 1.5})
    assert item["indices"] == [1, 2, 3, 4]
    assert item["parent"] == 3
    assert item["teacher"] == list("BCDE")
    assert item["candidates"] == list("bcde")
    assert row["parent"] == 4


@pytest.fixture
def local(tmp_path, monkeypatch):
    queue = driver.suite_queue
    monkeypatch.setattr(queue, "DATABASE", tmp_path / "test.sqlite")
    monkeypatch.setattr(driver, "inputs", lambda _: {})
    out = tmp_path / "out"
    out.mkdir()
    plan = {
        "owner": "unit",
        "run_id": driver.RUN,
        "paths": {"bank": str(tmp_path)},
        "inputs": {},
        "python": driver.platform.python_version(),
    }
    driver.write_json(out / "plan.json", plan)

    def reserve():
        queue.update(
            argparse.Namespace(
                command="reserve",
                run_id=driver.RUN,
                owner="unit",
                plan=out / "plan.json",
            )
        )

    return out, reserve


def test_unreserved_or_changed_plan_never_starts(local):
    out, reserve = local
    with pytest.raises(ValueError, match="reservation"):
        driver.run(out)
    reserve()
    with (out / "plan.json").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="reservation"):
        driver.run(out)
    assert not (out / "shards").exists()


def test_failure_finishes_queue_without_a_manifest(local, monkeypatch):
    out, reserve = local
    reserve()
    monkeypatch.setattr(driver, "inputs", lambda _: {"changed": True})
    with pytest.raises(ValueError, match="changed"):
        driver.run(out)
    assert not (out / "manifest.json").exists()
    status = driver.suite_queue.status()
    assert status["active"] is None
    assert status["history"][0]["decision"] == "stop"
    assert status["history"][0]["report_sha256"] == driver.study.digest(
        out / "report.json"
    )


def test_small_shared_run(local, monkeypatch):
    out, reserve = local

    class Fake:
        def __init__(self, *args):
            pass

        def remaining(self):
            return 60

        def grade(self, lines):
            return [json.loads(line) for line in lines]

        def review(self, requests):
            return [
                [[seed, 0.02, 0] for seed in request["seeds"]] for request in requests
            ]

    monkeypatch.setattr(driver, "Engines", Fake)
    monkeypatch.setattr(driver, "SHARD_ROWS", 2)
    limits = {
        "trainable_decisions": 4,
        "validation_nonterminal": 1,
        "teacher_nonterminal": 10,
        "exact_plays": 4,
        "train_shortlist_plays": 8,
    }
    for key, value in limits.items():
        monkeypatch.setitem(driver.LIMITS, key, value)
    for split, slots in (("train", [8, 13, 1, 3, 3]), ("valid", [8, 8])):
        n = len(slots)
        monkeypatch.setitem(
            driver.study.SPLIT["partitions"],
            split,
            {"retained": n, "legal_alternatives": 2 * n},
        )
        driver.write_rows(
            out.parent / (split + ".jsonl"),
            (
                {
                    "game": 3712 if split == "train" else 3100,
                    "turn": i,
                    "slot": slot,
                    "parent": 0,
                    "eq": [0, 0.01],
                    "candidates": [[0], [1]],
                    "teacher": [[0], [1]],
                    "exact": i == n - 1,
                }
                for i, slot in enumerate(slots)
            ),
        )
    reserve()
    driver.run(out)
    manifest = json.loads((out / "manifest.json").read_text())
    for name, digest in {**manifest["files"], **manifest["shards"]}.items():
        driver.study.checked(out / name, digest)
    train = list(map(json.loads, (out / "train.jsonl").read_text().splitlines()))
    valid = list(map(json.loads, (out / "valid.jsonl").read_text().splitlines()))
    assert len(train) == 4 and len(valid) == 2 and valid[-1]["exact"]
    assert train[0]["weights"]["targeted"] == 2 * train[3]["weights"]["targeted"]
    assert "weights" not in valid[0]
    assert manifest["counts"]["review_trial_plays"] == 3 * 18 * 36 * 2
    assert driver.suite_queue.status()["history"][0]["decision"] == "continue"
