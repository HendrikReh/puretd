"""Private-data-free checks for Contact 02."""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    import suite02 as protocol
    import suite02_fit as fit
    import suite02_games as games
    import suite02_labels as teacher
    import suite02_play as play
    import suite02_review as review
    import suite02_split as split
    import suite_audit_review_02 as audit
    import suite_splits as first
finally:
    sys.path.pop(0)


def test_sampling_is_fixed_without_replacement_and_restores_order():
    rows = [{"game": i // 10, "turn": i % 10} for i in range(100)]
    picked = split.select("train", rows, 40)
    assert picked == split.select("train", rows[::-1], 40)
    assert picked == [row for row in rows if row in picked]
    assert len(picked) == 40
    assert picked != split.select("validation", rows, 40)
    assert split.select("test", rows, 40) == rows
    with pytest.raises(ValueError, match="Insufficient"):
        split.select("validation", rows, 101)


@pytest.mark.parametrize("dice", [(5, 2), (2, 5)])
def test_last_checker_must_hit_before_bearing_off(dice):
    b = [0] * 26
    b[3], b[1], b[24] = 1, -1, -14
    direct = b.copy()
    direct[3] = 0
    hit = direct.copy()
    hit[1], hit[0] = 0, 1
    counts = Counter()
    assert games.check_last_checker(b, dice, [direct, hit], counts) == [hit]
    assert counts["short_terminal_removed"] == 1
    with pytest.raises(ValueError, match="Unexplained"):
        games.check_last_checker(b, dice, [direct], counts)
    b[1] = direct[1] = -2
    b[24] = direct[24] = -13
    assert games.check_last_checker(b, dice, [direct], counts) == [direct]


def test_all_seeds_are_disjoint_and_first_roll_is_non_double():
    groups = [set(games.game_ids(p)) for p in games.PARTS]
    assert sum(map(len, groups)) == len(set.union(*groups)) == 12288
    for i in range(200):
        a, b = next(games.rolls(protocol.PART["seed_base"] + i))
        assert 6 >= a > b >= 1


def test_roll_history_preserves_original_roller_until_expansion(tmp_path):
    board = (2, 3, *([0] * 22), -2, 1)
    f = tmp_path / "roots.bin"
    f.write_bytes(games.replay.ROOT_ROLL.pack(*board, 2, 1))
    (row,) = games.historical_rolls(f)
    assert row["board"] == board and row["dice"] == (2, 1)
    assert first.key(board) == first.key(first.flip(board))


def test_audit_catches_dropped_test_rows_and_exact_training_endings(
    tmp_path, monkeypatch
):
    def board(i):
        return [0, i, *([0] * 22), -1, 0]

    def decision(turn, root, left, right, slot=1):
        return {
            "board": board(root),
            "candidates": [board(left), board(right)],
            "turn": turn,
            "slot": slot,
            "dice": [5, 1],
        }

    def sample(_, *, experiment):
        assert experiment == protocol.CONTACT02
        yield (
            "test",
            {
                "game": 0,
                "seed": 1,
                "rows": [decision(0, 1, 2, 3), decision(1, 4, 5, 6, 0)],
            },
        )
        yield (
            "validation",
            {
                "game": 1,
                "seed": 2,
                "rows": [decision(0, 7, 5, 8), decision(1, 9, 10, 11)],
            },
        )
        yield (
            "train",
            {
                "game": 2,
                "seed": 3,
                "rows": [decision(0, 12, 0, 13), decision(1, 13, 14, 15)],
            },
        )

    monkeypatch.setattr(games, "games", sample)
    monkeypatch.setattr(
        protocol,
        "PART",
        {
            **{
                p: {"games": 1, "first": i, "decisions": 1}
                for i, p in enumerate(games.PARTS)
            },
            "minimum_test_decisions": 1,
        },
    )
    bank = tmp_path / "bank"
    deadline = time.monotonic() + 10
    parts = split.build(bank, None, set(), deadline)
    assert parts["train"]["counts"]["exact"] == 1
    assert parts["validation"]["counts"]["earlier_split"] == 1
    queries = {first.key(board(i)) for i in range(16)}
    assert (
        split.audit(bank, None, parts, set(), queries, deadline)[
            "cross_partition_overlaps"
        ]
        == 0
    )
    with pytest.raises(ValueError):
        split.audit(
            bank, None, parts, {first.key(first.flip(board(15)))}, queries, deadline
        )


def test_phase_failure_records_stop_and_never_uses_production_queue(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(protocol.queue, "DATABASE", tmp_path / "test.sqlite")
    monkeypatch.setattr(protocol, "LOG", tmp_path)
    monkeypatch.setattr(protocol.suite_fit, "other_work", lambda: False)

    def fail(out, deadline):
        assert protocol.queue.status()["active"]["run_id"] == out.name
        raise ValueError("partial")

    with pytest.raises(ValueError, match="partial"):
        protocol.run("test", 1, {}, fail)
    assert protocol.queue.status()["active"] is None
    record = protocol.queue.status()["history"][0]
    assert record["decision"] == "stop"
    assert "partial" in json.loads(Path(record["report"]).read_bytes())["error"]
    with pytest.raises(ValueError):
        protocol.previous("test")


def test_label_reader_rejects_test_games_and_out_of_order_rows(tmp_path):
    path = tmp_path / "rows"
    row = {
        "game": 4096,
        "seed": 13200004096,
        "turn": 1,
        "player": 1,
        "slot": 1,
        "candidates": [[1], [2]],
    }
    path.write_text(json.dumps(row) + "\n")
    assert len(list(teacher.source_rows(path, "train"))) == 1
    with pytest.raises(ValueError):
        list(teacher.source_rows(path, "validation"))
    path.write_text(json.dumps({**row, "game": 0, "seed": 13200000000}) + "\n")
    with pytest.raises(ValueError):
        list(teacher.source_rows(path, "train"))
    path.write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError):
        list(teacher.source_rows(path, "train"))


def example(i):
    return {
        "game": 4096 + i,
        "turn": 1,
        "player": 1,
        "slot": i % 16 + 1,
        "parent": 0,
        "exact": False,
        "eq": [0, 0.005],
        "candidates": [[0], [1]],
    }


def test_review_selection_includes_all_slots_and_strictly_training():
    rows = [example(i) for i in range(5000)]
    rows.append({**example(6000), "eq": [0, 0.00499]})
    n, chosen = review.choose(rows)
    assert n == 5000 and len(chosen) == 4096
    assert (n, chosen) == review.choose(rows[::-1])
    assert {row["slot"] for row in chosen} == set(range(1, 17))
    assert len({review.seed(chosen[0], i) for i in range(64)}) == 64
    with pytest.raises(ValueError):
        review.choose([{**example(1), "game": 3072}])
    with pytest.raises(ValueError):
        review.choose([example(3)] * 2)


def test_paired_confirmation_requires_amplitude_and_precision():
    assert review.confirm([0.005] * 64)["confirmed"]
    assert not review.confirm([0.00499] * 64)["confirmed"]
    assert not review.confirm([0.1, -0.08] * 32)["confirmed"]
    for scores in [[0.1] * 63, [float("nan")] * 64]:
        with pytest.raises(ValueError):
            review.confirm(scores)


def test_mass_and_stop_rule():
    with pytest.raises(ValueError):
        review.weights(65536, 1023)
    for count in (1024, 1800, 4096):
        w = review.weights(65536, count)
        assert w[True] * count == pytest.approx(0.15 * 65536)
        assert w[True] * count + w[False] * (65536 - count) == pytest.approx(65536)
        assert w[True] <= 9.6


def test_review_audit_distinguishes_small_gains_from_large_uncertainty():
    rows = [
        {"scores": scores, **review.confirm(scores)}
        for scores in ([0.005] * 64, [0.004] * 64, [0.1, -0.08] * 32)
    ]
    assert audit.summary(rows) == {
        "below_minimum_gain": 1,
        "sufficient_gain_but_imprecise": 1,
        "confirmed": 1,
        "median_paired_se_mEq": 0.0,
    }
    rows[2]["confirmed"] = True
    with pytest.raises(ValueError, match="confirmation"):
        audit.summary(rows)
    rows[1]["scores"][0] = float("nan")
    with pytest.raises(ValueError, match="trial scores"):
        audit.summary(rows)


def test_completed_review_below_minimum_cannot_start_fit(tmp_path, monkeypatch):
    monkeypatch.setattr(protocol.queue, "DATABASE", tmp_path / "test.sqlite")
    monkeypatch.setattr(protocol, "LOG", tmp_path)
    monkeypatch.setattr(protocol.suite_fit, "other_work", lambda: False)
    monkeypatch.setattr(
        teacher, "completed", lambda experiment: (tmp_path, {"files": {}})
    )
    result = {"advance": False, "confirmed": 1023, "labels": {}}
    protocol.run("review", 1, {}, lambda out, deadline: result)
    status = protocol.queue.status()
    assert status["active"] is None
    assert status["history"][0]["decision"] == "stop"
    with pytest.raises(ValueError, match="No successful predecessor"):
        fit.prepared()
    monkeypatch.setattr(
        protocol, "previous", lambda phase, experiment: (tmp_path, result)
    )
    with pytest.raises(ValueError, match="insufficient confirmations"):
        fit.prepared()
    assert not (tmp_path / "suite-contact-fit-02").exists()


def test_paired_continuation_keeps_mover_perspective_on_terminal_outcomes():
    single = [0] * 26
    single[12] = -14
    gammon = single.copy()
    gammon[12] = -15
    for player in (0, 1):
        row = {**example(2), "teacher": gammon, "parent": single, "player": player}
        assert review.trial(row, 0, bytearray()) == 1
        assert review.trial({**row, "parent": gammon}, 0, bytearray()) == 0
        assert (
            review.trial({**row, "teacher": single, "parent": gammon}, 0, bytearray())
            == -1
        )


def test_validation_gains_and_regressions_do_not_drop_agreements():
    rows = [example(0), {**example(1), "eq": [0, -0.002]}, example(2)]
    report = fit.changes(rows, [1, 1, 0])
    assert report["all"]["changed"] == 2
    assert report["all"]["gains_pr"] == pytest.approx(2.5 / 3)
    assert report["all"]["regressions_pr"] == pytest.approx(-1 / 3)
    assert report["1"]["decisions"] == 1


def test_direct_comparison_cannot_use_an_incomplete_arm_or_repeat_seeds():
    healthy = {"healthy": True, "tier1": False}
    assert play.eligible({"broad": healthy, "targeted": healthy}) == []
    assert play.eligible(
        {"broad": healthy, "targeted": {**healthy, "tier1": True}}
    ) == ["targeted"]
    with pytest.raises(ValueError):
        play.eligible({"targeted": healthy})
    with pytest.raises(ValueError):
        play.eligible({"broad": healthy, "targeted": {**healthy, "healthy": False}})
    assert play.settings("tier1")["seed"] != play.settings("development")["seed"]


def test_paired_trial_zero_after_paths_merge(monkeypatch):
    class Same:
        def best_move(self, state, dice):
            return (
                0,
                review.continuation.after([0] + [0] * 22 + [1, -1, 0], state.turn),
                0,
            )

        def dice_values(self, state):
            return [0.0] * 21

    monkeypatch.setattr(review, "parent", Same(), raising=False)
    monkeypatch.setattr(review, "reference", Same(), raising=False)
    first = [0] * 26
    first[4], first[21] = 1, -1
    second = first.copy()
    second[4], second[5] = 0, 1
    packet = bytearray()
    result = review.trial({**example(0), "teacher": first, "parent": second}, 1, packet)
    assert result == 0.0 and len(packet) == 2 * games.replay.ROOT_ROLL.size
