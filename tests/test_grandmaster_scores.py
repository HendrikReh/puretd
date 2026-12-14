import json

import pytest

from tools.grandmaster_scores import (
    BASE,
    compare,
    cube,
    deep,
    paired_pr,
    read,
    train_board,
)


def test_seeded_bootstrap_is_independent_of_input_order():
    pairs = [(i // 2, i / 123.0, i / 41.0) for i in range(63)]
    assert paired_pr(pairs) == paired_pr(reversed(pairs))


def test_common_checker_sample(tmp_path):
    files = []
    for i in range(2):
        path = tmp_path / f"{i}.jsonl"
        with path.open("w") as out:
            for n in range(3):
                for level in ["0-ply", "1-ply", BASE, "2-ply clamp"]:
                    loss = None if level == "0-ply" and i == n else (i + 1) * 0.01
                    print(
                        json.dumps(
                            {
                                "board": [n],
                                "value": 1,
                                "owner": "Centered",
                                "kind": "checker",
                                "tier": level,
                                "suite": "pool",
                                "loss": loss,
                            }
                        ),
                        file=out,
                    )
        files.append(read(path))
    report = compare(files)
    assert report["checker"]["n"] == 1
    assert report["checker"][BASE] == [5, 10]


def test_bar_rule_has_no_access_to_holdout_labels():
    boards = [(bar, n, 0) for bar in (0, 1) for n in range(-15, 16)]
    files = []
    for x in [0.76, 0.84]:
        f = {}
        for board in boards:
            key = (board, 1, "Centered", (), "offer")
            # Deliberately reverse the relationship on held-out boards.
            prefer_high = bool(board[0]) == train_board(board)
            loss = 0 if prefer_high == (x == 0.84) else 0.01
            f[key] = {BASE: {"loss": loss, "x": x}}
        files.append(f)
    result = cube(files, {boards[0]})
    assert result["bar"]["selected_x"] == 0.84
    assert result["no_bar"]["selected_x"] == 0.76
    assert result["bar"]["held_out"]["gain"] == pytest.approx(-5)
    assert result["combined"]["decisions"] == sum(
        not train_board(b) for b in boards[1:]
    )
    with pytest.raises(ValueError, match="alternative"):
        cube(files[:1], set())
    files[0].popitem()
    with pytest.raises(ValueError, match="identical"):
        cube(files, set())


def test_deep_policy_is_blind_to_reference_and_clusters_subdecisions():
    def case(dt, kind):
        return ((dt,), 1, "Centered", (), kind), {
            BASE: {"nd": 0.2, "dt": dt, "loss": 0.02},
            "3-ply prototype": {"loss": 0.01},
        }

    report = deep(dict([case(1.02, "offer"), case(1.02, "take"), case(0.6, "offer")]))
    assert report["boards"] == 2
    assert report["expanded"] == 1
    assert report["decisions"] == 3
    assert report["gain"] == pytest.approx(10 / 3)
    with pytest.raises(ValueError, match="no paired"):
        paired_pr([])
