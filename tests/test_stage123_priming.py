"""Stage 12.3 may share roots across dice within one development split only."""

import json

import pytest

from tools import stage122_contact as fit


def case(**changes):
    b = [0] * 26
    b[3], b[8] = 4, -2
    a = b.copy()
    a[3] -= 1
    a[2] += 1
    c = a.copy()
    c[2], c[1] = 0, 1
    return dict(
        {
            "board": b,
            "candidates": [a, c],
            "eq": [0.03, 0.01],
            "slot": 10,
            "turn": 12,
            "game": 1101,
            "parent": 0,
            "prob5": 0,
            "dice": [5, 1],
        },
        **changes,
    )


def bank(tmp_path, rows, *, protected=None, split="train"):
    p = tmp_path / "decisions.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return list(
        fit.rows(
            p,
            fit.digest(p),
            split,
            [10],
            protected if protected is not None else set(),
            augmented=True,
        )
    )


def test_multiple_rolls_allowed_only_for_the_same_priming_turn(tmp_path):
    assert len(bank(tmp_path, [case(), case(dice=[4, 4])])) == 2
    for changes in (
        {"dice": [1, 5]},
        {"dice": [4, 2], "game": 1102},
        {"dice": [4, 2], "turn": 10},
        {"slot": 7},
        {"dice": [7, 2]},
        {"dice": [1]},
        {"game": 500},
    ):
        with pytest.raises(ValueError):
            bank(tmp_path, [case(), case(**changes)])


def test_dice_do_not_allow_validation_leakage(tmp_path):
    protected = set()
    bank(tmp_path, [case(game=900)], protected=protected, split="valid")
    with pytest.raises(ValueError):
        bank(tmp_path, [case(dice=[2, 2])], protected=protected)


def test_contact_schedules_are_explicit_and_separate():
    assert fit.schedule("stage12.2", [1, 8, 10, 13, 14]) == (fit.SEED, fit.ARMS)
    seed, arms = fit.schedule("stage12.3", [10])
    assert seed != fit.SEED and arms != fit.ARMS
    for protocol, slots in [
        ("stage12.3", [1, 8, 10, 13, 14]),
        ("stage12.2", [10]),
        ("stage12.3", [7]),
        ("unknown", [10]),
    ]:
        with pytest.raises(ValueError):
            fit.schedule(protocol, slots)
