"""Synthetic tests of phase attribution, paired dice and referee alignment."""

import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    import suite_audit_diagnosis as audit
    import suite_continuation as continuation
    import suite_diagnose as diagnosis
    import suite_replay as replay
finally:
    sys.path.pop(0)


def test_modes_partition_all_root_slots():
    for slot in range(24):
        assert replay.policy("full", slot, "broad") == "broad"
        contact = replay.policy("contact", slot, "broad")
        outside = replay.policy("outside", slot, "broad")
        assert {contact, outside} == {"broad", "parent"}
        assert (contact == "broad") == (1 <= slot <= 16)


def test_non_double_carries_twice_the_probability_and_order_is_irrelevant():
    scores = [1 if a == b else 0 for a, b in replay.DICE]
    assert replay.correction(scores, (3, 3)) == pytest.approx(5 / 6)
    assert replay.correction(scores, (3, 5)) == pytest.approx(-1 / 6)
    scores[replay.DICE.index((2, 6))] = 3
    assert replay.correction(scores, (6, 2)) == pytest.approx(3 - 12 / 36)


@pytest.mark.parametrize("mover", [0, 1])
def test_successor_preserves_bar_off_and_original_colors(mover):
    state = continuation.BoardState([8] + [0] * 22 + [-9], [2, 1], [5, 5], 1 - mover)
    board = replay.view(state, mover)
    decoded = continuation.after(list(board), mover)
    assert (decoded.points, decoded.bar, decoded.off, decoded.turn) == (
        state.points,
        state.bar,
        state.off,
        state.turn,
    )
    assert board[25] == state.bar[mover]
    assert replay.ROOT_ROLL.unpack(replay.ROOT_ROLL.pack(*board, 2, 4)) == (
        *board,
        2,
        4,
    )


def test_replay_checks_each_leg_and_keeps_pairs_in_contrasts():
    sample = np.zeros((3, 3, 2, 3))
    sample[:, 0, :, 0] = [[2, -1], [1, -1], [1, -2]]
    sample[:, 1, :, 0] = sample[:, 0, :, 0]
    sample[:, 1, :, 1] = 0.001
    result = replay.contrasts(sample)
    assert result["full_minus_contact"]["mean_mEq"] == pytest.approx(1)
    assert result["full_minus_contact"]["se_mEq"] == pytest.approx(0)
    assert result["interaction"]["mean_mEq"] == pytest.approx(1)
    with pytest.raises(ValueError, match="archive"):
        replay.check_full({"full": sample[0, 0]}, sample[0, 0, ::-1])


def test_pr_gap_is_the_difference_of_paired_losses():
    def observations(value):
        return [
            {
                "game": g,
                "turn": s,
                "slot": s,
                "picks": {"parent": 0, "broad": 1, "targeted": 1},
                "eq": [0, value],
            }
            for g in range(2)
            for s in (1, 8, 13, 9)
        ]

    g, t = observations(0.01), observations(-0.02)
    result = diagnosis.matched_contrasts(g, t, 2, resamples=20)
    assert result["all"]["targeted"]["pr"] == pytest.approx(15)
    assert result["1"]["broad"]["disagreements"] == 2
    with pytest.raises(ValueError, match="Unmatched"):
        diagnosis.matched_contrasts(g, t[::-1], 2, resamples=20)


def test_grade_flips_next_roller_and_preserves_terminal():
    board = list(replay.view(continuation.BoardState.initial(), 0))

    def check(probs, eq):
        assert eq == pytest.approx(-0.2)
        assert probs[0] == 0.6

    assert diagnosis.gnu_value(board, [0.6, 0, 0, 0, 0, 0.2], check) == -0.2
    finish = [0] * 26
    finish[16] = -15
    assert diagnosis.gnu_value(finish, None, check) == 2
    with pytest.raises(ValueError):
        diagnosis.gnu_value(board, None, check)


def test_path_totals_include_unaffected_games_and_keep_same_pair_together():
    counts = {arm: np.zeros((24, 3), dtype=int) for arm in replay.ARMS}
    counts["broad"][1] = [6, 4, 2]
    rows = [
        {
            "arm": "broad",
            "slot": 1,
            "pair": 1,
            "leg": leg,
            "turn": 3,
            "gnubg": 0.002,
            "tachi": -0.004,
        }
        for leg in (0, 1)
    ]
    report = diagnosis.aggregate(rows, counts, 2)["broad"]
    assert report["all"]["gnubg"]["mean_mEq"] == pytest.approx(1)
    assert report["ordinary"]["gnubg"]["se_mEq"] == pytest.approx(1)
    assert report["slot1"]["tachi"]["mean_mEq"] == pytest.approx(-2)
    assert report["race"]["changes"] == 0
    with pytest.raises(ValueError, match="Missing"):
        diagnosis.aggregate(rows[:1], counts, 2)
    with pytest.raises(ValueError, match="Duplicate"):
        diagnosis.aggregate(rows * 2, counts, 2)


def test_original_stream_skips_opening_and_resumes_after_current_turn():
    rng = random.Random(replay.pair_seed(continuation.SEED, 11))
    state, _ = replay.opening_roll(rng)
    dice = [rng.randint(1, 6), rng.randint(1, 6)]
    assert (
        continuation.stream(11, 1 - state.turn, 1, 0, dice).getstate() == rng.getstate()
    )
    with pytest.raises(ValueError, match="roll"):
        continuation.stream(11, state.turn, 1, 0, dice)
    assert (
        continuation.stream(11, 0, 1, 2, dice).getstate()
        != continuation.stream(11, 0, 1, 3, dice).getstate()
    )


def test_original_path_differences_reconstruct_both_raw_and_adjusted():
    original = np.zeros((2, 3, 2, 3))
    original[1, 0, :, 0] = [2, -1]
    original[1, 0, :, 1] = [0.2, -0.1]
    scores = np.zeros((2, 9, 2))
    scores[1, 0] = [0.5, 0.45]
    continuation.validate(scores, original)
    with pytest.raises(ValueError, match="reproduce"):
        continuation.validate(scores[::-1], original)


def test_aborted_diagnosis_releases_private_test_queue(tmp_path, monkeypatch):
    monkeypatch.setattr(replay.queue, "DATABASE", tmp_path / "queue.sqlite")
    job = tmp_path / "job"
    job.mkdir()

    def fail(out, deadline):
        assert replay.queue.status()["active"]["run_id"] == job.name
        raise ValueError("partial")

    with pytest.raises(ValueError, match="partial"):
        replay.reserved(job, {}, fail)
    assert replay.queue.status()["active"] is None
    report = json.loads((job / "report.json").read_bytes())
    assert "partial" in report["error"]
    assert report["decision"] == "stop"
    assert "results" not in report


def test_preference_split_keeps_ties_and_excludes_original_dice():
    rows = [
        {"arm": "broad", "pair": 0, "gnubg": g, "tachi": t}
        for g, t in [(1, 1), (-1, -1), (0, 1), (1, -1)]
    ]
    values = np.ones((4, 9, 2))
    values[:, 1:, 1] = np.asarray([0.004, -0.002, 0.001, -0.003])[:, None]
    split = audit.partition(rows, values, pairs=2)["broad"]["by_judgment"]
    assert split["both_favor"]["mean_mEq"] == pytest.approx(1)
    assert split["both_oppose"]["mean_mEq"] == pytest.approx(-0.5)
    assert split["mixed_or_tied"]["mean_mEq"] == pytest.approx(-0.5)


def test_proposed_pilot_binds_baselines_order_and_work_limits():
    import hashlib

    folder = replay.study.SUITE
    plan = json.loads((folder / "suite-contact-02.json").read_bytes())
    frozen = replay.study.load(
        folder / "suite-contact-evaluation-01.json", plan["previous_freeze_sha256"]
    )
    assert plan["previous_protocol_sha256"] == replay.study.PLAN_SHA256
    for name in ("parent.pt", "parent.bin", "reference.pt"):
        assert plan["pinned_inputs"][name.replace(".", "_")] == frozen["models"][name]
    split = plan["partition"]
    ids = set()
    for part in ("test", "validation", "train"):
        first = split["seed_base"] + split[part]["first"]
        games = range(first, first + split[part]["games"])
        assert ids.isdisjoint(games)
        ids.update(games)
    previous = replay.study.SPLIT
    assert ids.isdisjoint(
        range(
            previous["seed"],
            previous["seed"] + sum(v["games"] for v in previous["partitions"].values()),
        )
    )
    game = plan["paired_games"]
    assert (
        len({game["development"]["seed"], game["tier1"]["seed"], continuation.SEED})
        == 3
    )
    fit = plan["fit"]
    n = split["train"]["decisions"]
    order = b"".join(v.tobytes() for v in replay.study.orders(fit["order_seed"], n))
    assert hashlib.sha256(order).hexdigest() == fit["shuffle_sha256"]
    assert (
        fit["visits_per_arm"]
        == fit["epochs"] * n
        == fit["updates_per_arm"] * fit["batch"]
    )
    review = plan["review"]
    assert (
        2 * review["maximum_changes"] * review["paired_trials"]
        == review["max_trial_plays"]
    )
    assert review["confirmed_ranking_share"] * n / review[
        "min_confirmed"
    ] == pytest.approx(9.6)
