import json

import numpy as np
import pytest

from backgammon_engine import get_legal_plays
from encoding import Perspective196Encoder
from tools import grandmaster_contact as gc


def test_board_key_covers_asymmetric_bar_and_turns():
    b = [1] + [0] * 24 + [2]
    b[4], b[21] = -9, 10
    other = [2] + [-p for p in b[24:0:-1]] + [1]
    assert gc.board_key(other) == gc.board_key(b)
    pos = gc.state(b)
    assert pos.bar == [2, 1] and pos.off == [3, 5]
    pos.turn = 1
    enc = Perspective196Encoder()
    np.testing.assert_equal(enc.encode(pos), enc.encode(gc.state(other)))
    blocked = set()
    gc.protect({"kind": "checker", "board": b, "dice": [1, 2]}, blocked)
    assert gc.feature_key(enc.encode(pos)) in blocked
    for _, after in get_legal_plays(gc.state(b), (1, 2)):
        for after.turn in (0, 1):
            assert gc.feature_key(enc.encode(after)) in blocked


def test_feature_fingerprint_ignores_roundoff_but_not_off_count():
    x = np.zeros(196, dtype=np.float32)
    x[97] = 7 / 15
    key = gc.feature_key(x)
    x[97] = np.nextafter(x[97], np.float32(1))
    assert gc.feature_key(x) == key
    x[97] = 8 / 15
    assert gc.feature_key(x) != key


def test_holdout_or_duplicate_filters_entire_triple():
    x = np.zeros((9, 196), dtype=np.float32)
    for i, row in enumerate(x):
        row[i] = 1
    tags = np.array([2] * 3 + [4] * 6)
    x[8] = x[3]
    assert gc.clean_triples(x, tags, {gc.feature_key(x[5])}).tolist() == [[0, 3, 4]]
    tags[2] = 4
    with pytest.raises(ValueError, match="successors"):
        gc.clean_triples(x, tags, set())


def test_split_excludes_old_boards_and_detects_changes(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    dest = tmp_path / "dest"
    records = []
    for i in range(5):
        b = [0] * 26
        b[4 + i], b[19] = -15, 15
        records.append(
            {
                "kind": "checker",
                "board": b,
                "dice": [2, 3],
                "cube_owner": "player",
                "moves": [{"eval_level": "Rollout"}] * 2,
            }
        )
    old = tmp_path / "old.jsonl"
    old.write_text(json.dumps(records[0]))
    for name in (*gc.SUITES, "snake broad"):
        file = source / f"{name} rollout.jsonl"
        file.write_text("".join(json.dumps(r) + "\n" for r in records))
    gc.split(source, dest, [old])
    assert gc.load_blocked(dest)
    paths = [dest / phase / "refs/containment rollout.jsonl" for phase in ("a", "d")]
    sets = [
        {tuple(json.loads(line)["board"]) for line in p.read_text().splitlines()}
        for p in paths
    ]
    assert sets[0].isdisjoint(sets[1])
    assert sets[0] | sets[1] == {tuple(r["board"]) for r in records[1:]}
    paths[0].write_text("")
    with pytest.raises(ValueError, match="changed evaluation"):
        gc.load_blocked(dest)


def test_paired_score_uses_only_common_grades_at_each_depth(tmp_path):
    paths = [tmp_path / f"{i}.jsonl" for i in range(2)]
    for i, path in enumerate(paths):
        with path.open("w") as f:
            for tier in ("0-ply", gc.BASE):
                for b in (0, 1):
                    loss = None if b and i and tier == "0-ply" else 0.01 * (1 - i)
                    print(
                        json.dumps(
                            {
                                "board": [b],
                                "value": 1,
                                "owner": "White",
                                "kind": "checker",
                                "dice": [2, 1],
                                "suite": "test",
                                "loss": loss,
                                "tier": tier,
                            }
                        ),
                        file=f,
                    )
    result = gc.score(paths)
    assert result["0-ply"]["checker"]["graded"] == 1
    assert result[gc.BASE]["checker"]["graded"] == 2
    assert result[gc.BASE]["checker"]["0_vs_1"]["gain"] == pytest.approx(5.0)
    paths[0].write_text(paths[0].read_text().splitlines()[0])
    with pytest.raises(ValueError, match="matching"):
        gc.score(paths)


@pytest.mark.parametrize("turn", [0, 1])
def test_encoded_pip_gaps_agree_with_game_engine(turn):
    from backgammon_engine import pip_count

    b = [2] + [0] * 24 + [1]
    b[3], b[7], b[23] = -9, 8, 4
    pos = gc.state(b)
    pos.turn = turn
    white, black = pip_count(pos)
    x = Perspective196Encoder().encode(pos)
    assert gc.pip_gaps(x[None, :]).item() == abs(white - black)
