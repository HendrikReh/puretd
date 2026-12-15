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


def test_extreme_contact_checks_pip_direction_bar_quota_and_boundary():
    b = [0] * 26
    b[10] = 15
    b[24] = -10
    on_bar = b.copy()
    on_bar[10] -= 1
    on_bar[25] += 1
    encoder = Perspective196Encoder()
    vectors = []
    for board in (b, on_bar):
        for turn in (0, 1):
            pos = gc.state(board)
            pos.turn = turn
            vectors.append(encoder.encode(pos))
    assert gc.pip_deficits(np.stack(vectors)).tolist() == [140, -140, 155, -155]
    quotas = [654, 272, 108, 54]
    meta = {"seed": 731020, "extreme_sample": [140, quotas]}
    x = np.repeat(np.stack(vectors), quotas, axis=0)
    gc.verify_extreme(x, meta)
    x[0] = vectors[1]
    with pytest.raises(ValueError, match="quotas"):
        gc.verify_extreme(x, meta)
    b[24] -= 1
    x[0] = encoder.encode(gc.state(b))
    with pytest.raises(ValueError, match="gaps"):
        gc.verify_extreme(x, meta)
    with pytest.raises(ValueError, match="configuration"):
        gc.verify_extreme(x, {**meta, "seed": 731021})


def test_extreme_decision_score_keeps_both_directions_and_general_sample(tmp_path):
    paths = [tmp_path / f"model{i}.jsonl" for i in range(2)]
    for i, path in enumerate(paths):
        with path.open("w") as file:
            for tier in ("0-ply", gc.BASE):
                for points, loss in (
                    ((10, 24), 0.02),
                    ((15, 1), 0.04),
                    ((8, 24), 0.06),
                ):
                    board = [0] * 26
                    if points == (15, 1):
                        board[points[0]], board[points[1]] = 10, -15
                    else:
                        board[points[0]], board[points[1]] = 15, -10
                    row = {
                        "board": board,
                        "value": 1,
                        "owner": "White",
                        "kind": "checker",
                        "dice": [3, 2],
                        "tier": tier,
                        "suite": "test",
                        "loss": loss * (1 - i),
                    }
                    print(json.dumps(row), file=file)
    result = gc.score(paths, extreme=True)[gc.BASE]
    assert result["checker"]["graded"] == 3
    assert result["checker/extreme"]["graded"] == 2
    assert result["checker/trailing"]["model0_vs_model1"]["gain"] == pytest.approx(10)
    assert result["checker/leading"]["model0_vs_model1"]["gain"] == pytest.approx(20)


def pre_board(deficit):
    # All fifteen opposing checkers on the ace point have fifteen pips left.
    b = [0] * 26
    n, remainder = divmod(deficit + 15, 15)
    b[24] = -15
    b[n] = 15 - remainder
    b[n + 1] = remainder
    return b


def test_pre_bearoff_bands_check_eligible_count_seed_and_off_features():
    encoder = Perspective196Encoder()
    vectors = np.stack([encoder.encode(gc.state(pre_board(d))) for d in (170, 200)])
    x = np.tile(np.repeat(vectors, 80, axis=0), (3, 1))
    triples = np.array([[i, 160 + 2 * i, 161 + 2 * i] for i in range(160)])
    cfg = {"seed": 840100, "pre_bearoff": "single-runner-170-200-v1"}
    low, high = gc.pre_bearoff_groups(x, triples, cfg)
    np.testing.assert_array_equal(low, triples[:80])
    np.testing.assert_array_equal(high, triples[80:])
    with pytest.raises(ValueError, match="fewer than"):
        gc.pre_bearoff_groups(x, triples[17:], cfg)
    with pytest.raises(ValueError, match="seed"):
        gc.pre_bearoff_groups(x, triples, {**cfg, "seed": 44})
    x[-1, 195] = 1 / 15
    with pytest.raises(ValueError, match="borne off"):
        gc.pre_bearoff_groups(x, triples, cfg)
    x[-1, 195] = 0
    x[0] = encoder.encode(gc.state(pre_board(169)))
    with pytest.raises(ValueError, match="quotas"):
        gc.pre_bearoff_groups(x, triples, cfg)


def test_pre_bearoff_score_requires_trailing_and_all_checkers(tmp_path):
    paths = [tmp_path / f"model{i}.jsonl" for i in range(2)]
    off = pre_board(201)
    off[24] += 1
    ahead = [-v for v in reversed(pre_board(201))]
    boards = [pre_board(d) for d in (169, 170, 199, 200)] + [off, ahead]
    for i, p in enumerate(paths):
        with p.open("w") as f:
            for tier in ("0-ply", gc.BASE):
                for b in boards:
                    print(
                        json.dumps(
                            {
                                "board": b,
                                "value": 1,
                                "owner": "White",
                                "kind": "checker",
                                "dice": [4, 3],
                                "suite": "test",
                                "tier": tier,
                                "loss": 0.01 * i,
                            }
                        ),
                        file=f,
                    )
    s = gc.score(paths, pre_bearoff=True)[gc.BASE]
    assert s["checker"]["graded"] == 6
    assert s["checker/pre"]["graded"] == 3
    assert s["checker/pre170"]["graded"] == 2
    assert s["checker/pre200"]["graded"] == 1


def test_trace_separates_screening_from_ranking_and_missing_grades():
    from tools.grandmaster_pre_bearoff import summarize

    rows = []
    baseline = {}
    for i, (kept, loss) in enumerate([(True, 0.01), (False, None)]):
        board = pre_board(200 + i)
        baseline[(tuple(board), (1, 3))] = 0.1
        rows.append(
            {
                "board": board,
                "dice": [1, 3],
                "candidates": [
                    {"rank0": 2, "loss": loss, "picked": False, "kept": False},
                    {"rank0": 1, "loss": 0.1, "picked": True, "kept": True},
                    {"rank0": 7, "loss": 0.0, "picked": False, "kept": kept},
                ],
            }
        )
    s = summarize(rows, baseline)
    assert s["misses_screened_out"] == s["misses_evaluated"] == 1
    assert s["misses_outside_top_two"] == 2
    assert s["shared_grades"] == 1 and s["better"] == 1
    assert s["base_pr"] == 50 and s["all_roots_pr"] == 5
    with pytest.raises(ValueError, match="duplicate"):
        summarize(rows + [rows[0]], baseline)
    rows[0]["candidates"][1]["loss"] = 0.2
    with pytest.raises(ValueError, match="baseline"):
        summarize(rows, baseline)


def test_pair_stats_uses_opponent_perspective_and_counts_strict_preferences():
    from tools.grandmaster_pre_bearoff import pair_stats

    target = np.array([[0, 0.4, 0.1], [0, -0.2, 0.5], [0, 0.2, 0.2]])
    model = np.array([[0, 0.2, 0.1], [0, 0.4, -0.1], [0, 0.2, 0.2]])
    s = pair_stats(model, target)
    assert s["rollout_prefers_rival"] == s["both_prefer_rival"] == 1
    assert s["model_prefers_rival"] == 2
    assert s["gap_mae_meq"] == pytest.approx(1400 / 3)
