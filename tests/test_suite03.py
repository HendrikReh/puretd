"""Private-data-free checks for the Contact 03 run."""

import hashlib
import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    import suite03 as driver
    import suite_splits as positions
finally:
    sys.path.pop(0)


def test_separate_reservations_cannot_fall_back_to_old_receipts(tmp_path, monkeypatch):
    driver.validate()
    p = driver.protocol
    monkeypatch.setattr(p, "LOG", tmp_path)
    monkeypatch.setattr(p.queue, "DATABASE", tmp_path / "test.sqlite")
    monkeypatch.setattr(p.suite_fit, "other_work", lambda: False)

    def work(out, deadline):
        assert p.queue.status()["active"]["run_id"] == out.name
        return {"run": out.name}

    p.run("splits", 1, {}, work)
    with pytest.raises(ValueError, match="predecessor"):
        p.previous("splits", driver.RUN)
    p.run("splits", 1, {}, work, experiment=driver.RUN)
    assert p.previous("splits", driver.RUN)[1]["run"] == "suite-contact-splits-03"
    assert p.previous("splits")[1]["run"] == "suite-contact-splits-02"
    assert p.queue.status()["active"] is None
    with pytest.raises(FileExistsError):
        p.run("splits", 1, {}, work, experiment=driver.RUN)


def row(i):
    return {
        "game": 4096 + i,
        "turn": 1,
        "player": 1,
        "parent": 0,
        "slot": i % 16 + 1,
        "seed": driver.RUN.seed_base + 4096 + i,
        "eq": [0, 0.005],
        "exact": False,
        "candidates": [[0], [1]],
    }


def test_new_source_and_sampling_namespace(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps(row(0)) + "\n")
    assert len(list(driver.teacher.source_rows(path, "train", driver.RUN))) == 1
    with pytest.raises(ValueError, match="Out-of-split"):
        list(driver.teacher.source_rows(path, "train"))
    rows = [row(i) for i in range(6200)]
    chosen = driver.split.select("train", rows, 100, driver.RUN)
    assert chosen != driver.split.select("train", rows, 100)
    assert chosen == sorted(chosen, key=lambda r: r["game"])
    n, sample = driver.review.choose(rows[::-1], driver.RUN)
    assert n == 6200 and len(sample) == 6144
    expected = sorted(
        range(4096, 10296),
        key=lambda g: hashlib.sha256(
            f"suite-contact-03/review/{g}/1".encode()
        ).digest(),
    )
    assert [r["game"] for r in sample] == expected[:6144]
    assert len(driver.review.choose(rows[:5200], driver.RUN)[1]) == 5200
    assert len(driver.review.choose(rows)[1]) == 4096
    seed = driver.review.seed(rows[0], 63, driver.RUN.name)
    assert seed == int.from_bytes(
        hashlib.sha256(b"suite-contact-03/rollout/4096/1/63").digest(), "little"
    )
    assert seed != driver.review.seed(rows[0], 63)


def test_exclude_raw_and_reversed_roll_successors(tmp_path, monkeypatch):
    history = driver.history
    monkeypatch.setattr(driver.protocol, "LOG", tmp_path)
    boards = [(0, i, *([0] * 22), -2, 0) for i in (1, 2, 3, 4)]
    raw, root, child, extra = [positions.key(b) for b in boards]
    (tmp_path / "queries.bin").write_bytes(raw)
    (tmp_path / "roots.bin").write_bytes(driver.replay.ROOT_ROLL.pack(*boards[1], 5, 2))

    def expand(lab, rows, deadline, counts):
        (r,) = rows
        assert r["board"] == boards[1] and r["dice"] == (5, 2)
        yield r["board"], [positions.flip(boards[2]), boards[3]]

    monkeypatch.setattr(history.games, "expand", expand)
    specs = {name: {"records": 1} for name in ("queries.bin", "roots.bin")}
    blocked = set()
    counts = history.protect_archives(specs, {raw, root, child}, blocked, None, 0)
    assert blocked == {raw, root, child} and extra not in blocked
    assert counts["roots.bin"]["additional_hits"] == 2
    specs["roots.bin"]["records"] = 2
    with pytest.raises(ValueError, match="Incomplete expansion"):
        history.protect_archives(specs, set(), set(), None, 0)


def test_small_pool_stops_before_workers(tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "SIZE", 1)
    monkeypatch.setattr(driver.protocol, "inputs", lambda: None)
    monkeypatch.setattr(driver.teacher, "completed", lambda run: (tmp_path, {}))
    monkeypatch.setattr(driver.teacher, "development", lambda run: (tmp_path, {}))
    monkeypatch.setattr(driver.review, "guard", lambda *args: set())
    (tmp_path / "train.jsonl").write_text(json.dumps(row(0)) + "\n")
    result = driver.reviewed(tmp_path, time.monotonic() + 1)
    assert result["advance"] is False
    assert result["trial_plays"] == 0 and not (tmp_path / "roots.bin").exists()


def test_independent_review_check_at_minimum_and_tampered_sample(tmp_path, monkeypatch):
    monkeypatch.setattr(
        driver.teacher, "completed", lambda run: (tmp_path, {"files": {}})
    )
    records = [row(i) for i in range(1024)]
    _, sample = driver.review.choose(records, driver.RUN)
    zeros = json.dumps({**row(0), "eq": [0, 0]}) + "\n"
    (tmp_path / "train.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records)
        + zeros * (driver.SIZE - len(records))
    )
    scores = [0.01] * 64
    driver.labels.write_rows(tmp_path / "selected.jsonl", sample)
    driver.labels.write_rows(
        tmp_path / "reviews.jsonl",
        [{**r, "scores": scores, **driver.review.confirm(scores)} for r in sample],
    )
    (tmp_path / "roots.bin").write_bytes(bytes(driver.replay.ROOT_ROLL.size))
    result = {
        "files": {
            name: driver.study.digest(tmp_path / name)
            for name in ("selected.jsonl", "reviews.jsonl", "roots.bin")
        },
        "labels": {},
        "eligible": 1024,
        "confirmed": 1024,
        "reviewed": 1024,
        "trial_plays": 131072,
        "advance": True,
        "targeted": driver.weight_audit(1024),
        "confirmed_by_slot": dict.fromkeys(range(1, 17), 64),
        "reviewed_by_slot": dict.fromkeys(range(1, 17), 64),
    }
    assert driver.verify_review(tmp_path, result)["paired_trials"] == 65536
    result["confirmed"] = 1023
    with pytest.raises(ValueError, match="Inconsistent"):
        driver.verify_review(tmp_path, result)


def test_weight_bounds_at_expanded_cap():
    for count in (1024, 5979, 6144):
        stats = driver.weight_audit(count)
        assert stats["confirmed"] <= 9.6
        assert stats["confirmed"] * count == pytest.approx(9830.4)
        assert stats["sum"] == pytest.approx(65536)
        assert 0 < stats["effective_size"] <= 65536
    for count in (1023, 6145):
        with pytest.raises(ValueError, match="Invalid confirmed"):
            driver.weight_audit(count)
