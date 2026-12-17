"""Exercise the freeze and both reference paths on synthetic data only."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    import suite_eval_stats as stats
    import suite_evaluate as driver
finally:
    sys.path.pop(0)


def record(game, turn, slot):
    return {"game": game, "turn": turn, "slot": slot, "candidates": [[1], [2]]}


def test_hash_sample_is_without_replacement_and_independent_of_order():
    records = [record(i, 7, 8) for i in range(120)]

    def sample(rows):
        return [rows[i]["game"] for i in stats.sample_indices(rows, 30)]

    ids = sample(records)
    assert len(set(ids)) == 30 and ids == sample(records[::-1])
    with pytest.raises(ValueError):
        stats.sample_indices(records, 121)


def test_paired_bootstrap_resamples_games_and_counts_agreements():
    scores = []
    # Unequal game sizes. The first game contributes twice as many decisions.
    for game in (0, 1):
        for i, slot in enumerate((8, 13, 1, 7) * (2 - game)):
            picks = {"parent": 1, "broad": 1, "targeted": game}
            scores.append(stats.observation(record(game, i, slot), [0.01, 0], picks))
    result = stats.paired_pr(scores, 2, 1000)
    assert result["targets"]["decisions"] == 9
    assert result["remaining"]["decisions"] == 3
    for group in result.values():
        assert group["broad"]["pr"] == 5
        assert group["broad-parent"]["ci95"] == [0, 0]
        assert group["targeted-broad"]["pr"] == pytest.approx(-10 / 3)
        assert group["targeted-broad"]["ci95"] == [-5, 0]
    assert result["all"]["targeted-broad"]["disagreements"] == 8


def test_incomplete_or_invalid_choices_cannot_be_scored():
    row = record(0, 0, 1)
    picks = {"parent": 0, "broad": 0, "targeted": 1}
    for scores in ([1], [1, float("nan")], [0, 4]):
        with pytest.raises(ValueError):
            stats.observation(row, scores, picks)
    with pytest.raises(ValueError):
        stats.observation(row, [1, 0], {**picks, "broad": 2})


def pairs():
    return {
        "pair_id": np.arange(4),
        "raw": np.array([[1, -1]] * 4),
        "luck": np.array([[0.1, 0.1], [-0.1, -0.1], [0.1, 0.1], [-0.12, -0.12]]),
        "turns": np.full((4, 2), 10),
        "corrected": np.full((4, 2), 9),
        "cube_value": np.ones((4, 2)),
        "ended_by_drop": np.zeros((4, 2)),
    }


def test_strength_uses_pair_means_and_separate_ci_gates():
    result, values = stats.pair_scores(pairs(), 4)
    np.testing.assert_allclose(values, [-0.1, 0.1, -0.1, 0.12])
    assert result["raw"]["mean_mEq"] == 0
    assert result["adjusted"]["mean_mEq"] == pytest.approx(5)
    assert result["tier1"] and not result["stage124_positive_lower_bound"]
    for field in ("pair_id", "corrected", "cube_value", "ended_by_drop"):
        broken = pairs()
        broken[field] += 1
        with pytest.raises(ValueError):
            stats.pair_scores(broken, 4)


def fixture(tmp_path, monkeypatch):
    (tmp_path / "freeze.json").write_text(json.dumps({"test": True}))
    monkeypatch.setattr(driver.queue, "DATABASE", tmp_path / "queue.db")
    monkeypatch.setattr(driver.fit_driver, "other_work", lambda: False)
    monkeypatch.setattr(driver, "verify_inputs", lambda *a: ({}, None, None))
    return driver.study.digest(tmp_path / "freeze.json")


def test_digest_check_precedes_any_sealed_read_or_claim(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(driver, "sealed", lambda _: pytest.fail("early access"))
    with pytest.raises(ValueError, match="Digest"):
        driver.run(tmp_path, "invalid")
    assert not (tmp_path / "started").exists()
    assert driver.queue.status()["active"] is None


def test_separate_reservations_and_negative_screen(tmp_path, monkeypatch):
    digest = fixture(tmp_path, monkeypatch)

    def score(phase, *args):
        assert driver.queue.status()["active"]["run_id"] == driver.run_id(phase)
        return {"tier1": False}

    monkeypatch.setattr(driver, "referee", score)
    monkeypatch.setattr(driver, "strength", score)
    for task in driver.TASKS:
        driver.phase(tmp_path, digest, {}, task)
        assert driver.queue.status()["active"] is None
        assert driver.completed(tmp_path / task, task)["decision"] == "stop"
    assert len(driver.queue.status()["history"]) == 4


def test_failed_referee_stops_and_releases_queue(tmp_path, monkeypatch):
    digest = fixture(tmp_path, monkeypatch)

    def fail(*args):
        raise ValueError("grade missing")

    monkeypatch.setattr(driver, "referee", fail)
    with pytest.raises(ValueError, match="grade missing"):
        driver.phase(tmp_path, digest, {}, "tachi")
    state = driver.queue.status()
    assert state["active"] is None and state["history"][0]["decision"] == "stop"
    with pytest.raises(ValueError, match="Incomplete"):
        driver.completed(tmp_path / "tachi", "tachi")
