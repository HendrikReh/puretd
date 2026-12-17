"""Protocol checks for game assignment, leakage and the unlabelled bank."""

import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    import suite_splits as split
finally:
    sys.path.pop(0)


def position(i):
    b = [0] * 26
    b[24] = -12
    b[i] = 10
    return tuple(b)


def row(i=1):
    return {
        "board": position(i),
        "turn": 0,
        "slot": 8,
        "dice": [4, 2],
        "candidates": [position(i + 1), position(i + 2)],
    }


def test_reverse_including_bars_and_protected_afterstates():
    b = list(position(1))
    b[0], b[25] = 2, 4
    other = split.flip(b)
    assert (other[0], other[25]) == (4, 2)
    assert split.key(other) == split.key(b)
    protected = {split.key(split.flip(position(3)))}
    raw = set()
    assert split.keep(row(), protected, set(), set(), raw) == "historical"
    assert raw == set(map(split.key, map(position, (1, 2, 3))))
    assert split.keep(row(3), set(), raw, set(), set()) == "earlier_split"


def test_rejected_test_alternative_reserves_a_different_training_roll():
    rejected = row()
    rejected["slot"] = 22
    earlier = set()
    assert split.keep(rejected, set(), set(), set(), earlier) == "other"
    train = row(5)
    train["candidates"][1] = split.flip(position(2))
    assert split.keep(train, set(), earlier, set(), set()) == "earlier_split"
    forced = row(9)
    forced["candidates"] = [forced["board"]]
    assert split.keep(forced, set(), set(), set(), earlier) == "forced"
    assert split.key(position(9)) in earlier


def test_repeated_root_different_roll():
    roots = set()
    assert split.keep(row(), set(), set(), roots, set()) == "kept"
    again = row()
    again["dice"] = [5, 5]
    assert split.keep(again, set(), set(), roots, set()) == "duplicate"


def synthetic_game(i):
    # Minimal structurally valid stream. Real move legality is audited in NeonDojo.
    rng = random.Random(split.SEED + i)
    rows = []
    for t, b in enumerate((split.START, position(1 + i * 3))):
        a, c = int(6 * rng.random()) + 1, int(6 * rng.random()) + 1
        while t == 0 and a == c:
            c = int(6 * rng.random()) + 1
        r = row(1 + i * 3)
        r.update(board=b, dice=sorted((a, c), reverse=True), turn=t)
        if t == 0:
            r["candidates"] = [split.flip(position(1 + i * 3))]
        else:
            r["candidates"][0] = [0] * 24 + [-(i + 1), 0]
        rows.append(r)
    return {"seed": split.SEED + i, "game": i, "rows": rows}


@pytest.mark.parametrize(
    "change", ["order", "label", "chain", "truncation", "duplicate", "dice"]
)
def test_raw_game_integrity(change):
    game = synthetic_game(0)
    split.validate_game(game, 0)
    first, second = game["rows"]
    if change == "order":
        game["seed"] += 1
    elif change == "label":
        first["best"] = 0
    elif change == "chain":
        second["board"] = position(11)
    elif change == "truncation":
        game["rows"].pop()
    elif change == "duplicate":
        second["candidates"] *= 2
    else:
        first["dice"] = [2, 2]
    with pytest.raises(ValueError):
        split.validate_game(game, 0)


@pytest.fixture
def history(tmp_path, monkeypatch):
    monkeypatch.setattr(split, "PARTS", tuple((name, 1, 1) for name in split.FILES))
    monkeypatch.setattr(split, "TARGETS", (8,))
    source = tmp_path / "proposed.jsonl"
    source.write_text("".join(json.dumps(synthetic_game(i)) + "\n" for i in range(3)))
    split.queries(source, tmp_path)
    data = tmp_path / "blocked.bin"
    data.write_bytes(split.key(split.START))
    meta = tmp_path / "history.json"
    split.save(
        meta,
        {
            "queries": split.sha(tmp_path / "queries.json"),
            "blocked": split.sha(data),
            "streams": 81296,
            "screen_games": 500000,
            "inherited": 14473134,
            "live_turns": 21162,
            "snake": 7200,
            "private": "local",
            "additional": "supplement",
            "hits": {"inherited": 1, "cube": 1, "screen": 1},
            "unique": 1,
        },
    )
    return meta


def test_shortfall_cannot_publish_partial_files(tmp_path, monkeypatch, history):
    bank = tmp_path / "bank"
    monkeypatch.setattr(split, "TARGETS", (8, 13))
    with pytest.raises(ValueError, match="Insufficient valid coverage"):
        split.freeze(tmp_path, bank, split.sha(history))
    assert not bank.exists()


def test_cannot_reuse_protected_hits_for_changed_games(tmp_path, history):
    with (tmp_path / "proposed.jsonl").open("a") as out:
        out.write("\n")
    with pytest.raises(ValueError, match="mismatched queries"):
        split.freeze(tmp_path, tmp_path / "bank", split.sha(history))


def test_published_receipt_matches_p1_protocol():
    root = Path(__file__).resolve().parents[1]
    receipt = json.loads(
        (root / "experiments/suite" / f"{split.PROTOCOL}.json").read_bytes()
    )
    assert receipt["run"] == split.PROTOCOL and receipt["seed"] == split.SEED
    assert tuple(receipt["target_slots"]) == split.TARGETS
    assert receipt["sealed"] == split.FILES["test"]
    assert set(receipt["development_files"].values()) == {
        split.FILES["train"],
        split.FILES["valid"],
    }
    index = 0
    for name, n, minimum in split.PARTS:
        part = receipt["partitions"][name]
        assert part["first_game"] == index and part["games"] == n
        assert part["retained"] >= minimum
        assert "game_sha256" not in part
        if name == "test":
            assert "contact_slots" not in part
        else:
            slots = part["contact_slots"]
            assert sum(slots.values()) == part["retained"]
            assert all(slots[str(t)] > 0 for t in split.TARGETS)
        index += n
    assert receipt["neondojo"]["protected_overlaps"] == 0
    assert receipt["neondojo"]["cross_split_overlaps"] == 0


def test_seal_verify_and_reject_changes(tmp_path, history):
    data = tmp_path / "blocked.bin"
    meta = history
    bank = tmp_path / "bank"
    split.freeze(tmp_path, bank, split.sha(meta))
    fingerprint = split.sha(bank / "manifest.json")
    split.verify(bank, fingerprint)
    assert json.loads((bank / "train.jsonl").read_text())["game"] == 2
    assert (bank / "sealed/test.jsonl").exists()
    with pytest.raises(FileExistsError):
        split.freeze(tmp_path, bank, split.sha(meta))
    with pytest.raises(ValueError):
        split.verify(bank, "0" * 64)
    (bank / "train.jsonl").write_text("")
    with pytest.raises(ValueError):
        split.verify(bank, fingerprint)
    data.write_bytes(split.key(position(1)))
    with pytest.raises(ValueError):
        split.freeze(tmp_path, tmp_path / "other", split.sha(meta))
    assert not (tmp_path / "other").exists()
