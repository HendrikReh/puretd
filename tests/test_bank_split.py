"""Cross-file game membership, exclusions and recovery before teacher work."""
from argparse import Namespace
import json
from pathlib import Path

import numpy as np
import pytest

from model import TDNetwork
from tools import bank_split as bank, distill
from tools.suite_games import digest

FIXTURE = Path(__file__).parents[1] / "experiments/suite/synthetic-games-v1.json"


def frozen(tmp_path):
    protected = tmp_path / "ids.json"
    protected.write_text("[]")
    args = Namespace(split_manifest=FIXTURE, protected=protected,
                     split_sha256="3b943bd5f8a59d487e1f815848564a29ff172ea918ba11928cff15824e964fdd")
    return args, bank.read_split(args)


def test_grouped_multiple_banks_discard_reorder_and_mirror(tmp_path):
    def make(name, points):
        x = np.zeros((len(points), 200), np.float32)
        for i, point in enumerate(points):
            x[i, 4 * point if point >= 0 else 98 + 4 * (24 + point)] = 1
        path = tmp_path / name
        np.savez(path, enc=x, **bank.game_index(x, [2, 0, 2], 3, 1))
        return path

    a, b = make("a.npz", [1, 2, 3, 4]), make("b.npz", [1, 2, -4, 6])
    ref = TDNetwork(hidden_sizes=[8], output_mode="equity", encoder_name="cubeful_perspective196")
    results = []
    for paths in ([a, b], [b, a]):
        split = bank.BankSplit(None)
        x, *_ = distill.load_rows_np(paths, ref, split=split)
        vi, ti, report = split.indices(x, .6, 3)
        assert not {split.groups[i] for i in vi} & {split.groups[i] for i in ti}
        assert not set(bank._board_ids(x[vi])) & set(bank._board_ids(x[ti]))
        assert report["status"] == "grouped-development"
        results.append({split.groups[i] for i in vi})
    assert results[0] == results[1]
    left, right = bank._board_ids(x[[2, 6]])
    assert left == right


def test_frozen_bank_reconstruction_and_refusal(tmp_path):
    args, manifest = frozen(tmp_path)
    mode = "cubeful-money"
    file = tmp_path / "rows.npz"
    bank.prepare(manifest, mode, "siblings", file)
    with np.load(file) as data:
        x = data["enc"]
        split = bank.BankSplit(manifest)
        split.add(data, x, mode)
        vi, ti, report = split.indices(x, .1, 7)
        assert report["train"] == report["validation"] == {"rows": 6, "games": 1}
        assert report["choices"]["train"]["earlier_split"] == 1
        assert set(split.groups[i] for i in ti) == {("synthetic", "c")}
        assert set(split.groups[i] for i in vi) == {("synthetic", "b")}
        assert split.indices(x, 0, 7)[1].tolist() == ti.tolist()
        with pytest.raises(ValueError, match="duplicate"):
            split.add(data, x, mode)
        with pytest.raises(ValueError, match="Unverified"):
            bank.BankSplit(manifest).add(data, x[::-1], mode)
        with pytest.raises(ValueError, match="external"):
            bank.BankSplit(None).add(data, x, mode)
    bad = tmp_path / "banks.npz"
    np.savez(bad, enc=x)
    with np.load(bad) as data, pytest.raises(ValueError, match="provenance"):
        bank.BankSplit(manifest).add(data, x, mode)
    args.protected.write_text(json.dumps(["00" * 26]))
    with pytest.raises(ValueError, match="catalogue"):
        bank.read_split(args)
    args.protected.write_text("[]")
    manifest["partitions"]["train"]["records"][0]["successors"].pop()
    args.split_manifest = tmp_path / "fake.json"
    args.split_manifest.write_text(json.dumps(manifest))
    args.split_sha256 = digest(manifest)
    with pytest.raises(ValueError, match="reproduce"):
        bank.read_split(args)


def test_verified_distill_filters_before_label_and_binds_resume(tmp_path, monkeypatch):
    args, manifest = frozen(tmp_path)
    path = tmp_path / "bank.npz"
    bank.prepare(manifest, "cubeless-money", "roots", path)
    with np.load(path) as data:
        original = dict(data)
    teacher = tmp_path / "teacher.pt"
    TDNetwork(hidden_sizes=[4], output_mode="equity").save(str(teacher))
    out = tmp_path / "student.pt"
    common = ["--teacher", str(teacher), "--rows", str(path), "--hidden", "4", "--epochs", "2",
              "--device", "cpu", "--split-manifest", str(FIXTURE), "--protected", str(args.protected),
              "--split-sha256", args.split_sha256, "--val-frac", "0", "--out", str(out)]
    calls = []
    label = distill.teacher_labels

    def observe(net, x, dev):
        calls.append(len(x))
        return label(net, x, dev)

    monkeypatch.setattr(distill, "teacher_labels", observe)
    result = distill.main(common, _interrupt_guard=Namespace(requested=True))
    assert calls == [1] and result["interrupted"]
    np.savez(path, **original, w=np.array([2., 3.]))
    with pytest.raises(ValueError, match="changed"):
        distill.main([*common, "--auto-resume"])
    assert calls == [1] and Path(result["resume_state_path"]).exists() and not out.exists()
    np.savez(path, **original, perspective="on-roll", unit="equity", w=np.array([2., 3.]), tgt=np.array([.5, -.8]))
    common[common.index(str(out))] = str(tmp_path / "weighted.pt")
    result = distill.main([*common, "--use-weights", "--use-bank-targets"])
    assert calls == [1]
    assert result["bank_split"]["train"]["rows"] == 1
    assert result["bank_split"]["validation"]["rows"] == 0


def test_encoded_ids_follow_signed_suite_order():
    from tools.suite_splits import key

    board = [0] * 26
    board[1], board[12], board[25] = -5, 2, 1
    x = next(bank._features({"board": board, "away": [0, 0], "owner": "centered",
                             "cube": 1}, "cubeless-money", "roots"))
    assert list(bank._board_ids(x[None])) == [key(board)]
    board[25] = 0
    x[96] = 0
    assert list(bank._board_ids(x[None])) == [key(board)]


def test_legacy_sample_preserves_seeded_order():
    split = bank.BankSplit(None)
    split.legacy = True
    vi, ti, report = split.indices(np.empty((20, 196)), .25, 7)
    assert report["status"] == "unvalidated-legacy"
    assert len(vi) == 5
    np.testing.assert_array_equal(np.concatenate([vi, ti]), np.random.default_rng(7).permutation(20))


@pytest.mark.parametrize("kind", ["roots", "siblings"])
def test_dmp_context(tmp_path, kind):
    _, manifest = frozen(tmp_path)
    row = manifest["partitions"]["train"]["records"][0]
    with pytest.raises(ValueError, match="one away"):
        list(bank._features(row, "dmp", kind))
    dmp = dict(row, away=[1, 1], jacoby=False)
    assert list(bank._features(dmp, "dmp", kind))
    with pytest.raises(ValueError, match="match-aware"):
        list(bank._features(dmp, "cubeless-money", kind))


def test_frozen_shards_require_all_validation_alternatives(tmp_path):
    _, manifest = frozen(tmp_path)
    path = tmp_path / "bank.npz"
    mode = "cubeless-prob5"
    bank.prepare(manifest, mode, "siblings", path)
    with np.load(path) as data:
        rows = dict(data)
    split = bank.BankSplit(manifest)
    for subset in (slice(None, -1), slice(-1, None)):
        np.savez(path, **dict(rows, enc=rows["enc"][subset], turn_ids=rows["turn_ids"][subset]))
        with np.load(path) as shard:
            split.add(shard, shard["enc"], mode)
        if subset.stop == -1:
            with pytest.raises(ValueError, match="Incomplete frozen"):
                split.indices(rows["enc"][:-1], .1, 7)
    vi, ti, _ = split.indices(rows["enc"], .1, 7)
    assert len(vi) == len(ti) == 3


def test_grouped_and_legacy_banks_cannot_mix(tmp_path):
    x = np.zeros((2, 196), dtype=np.float32)
    path = tmp_path / "rows.npz"
    split = bank.BankSplit(None)
    for metadata in ({}, bank.game_index(x, [2], 1, 0)):
        np.savez(path, enc=x, **metadata)
        with np.load(path) as data:
            split.add(data, x, "cubeless-money")
    with pytest.raises(ValueError, match="Cannot mix"):
        split.indices(np.vstack([x, x]), .1, 7)


def test_forced_pass_changes_actor_and_cube_owner(tmp_path):
    from tools.suite_splits import key

    _, manifest = frozen(tmp_path)
    row = next(r for r in manifest["partitions"]["test"]["records"] if r["game"] == "e")
    # Use only the synthetic board for this separate development case.
    blocked = dict(row, game="blocked", partition="train", owner="opponent", cube=2)
    child, = bank._features(blocked, "cubeful-money", "siblings")
    assert child[194] == .5 and child[96] == 0
    assert child[196:].tolist() == [0, 1, 0, 1]
    assert list(bank._board_ids(child[None])) == [key(blocked["board"])]
