"""Contact 04 protocol checks use synthetic data only."""

import copy
import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    import suite04 as driver
    import suite04_audit as audit
    import suite04_review as review
    import suite04_targets as targets
finally:
    sys.path.pop(0)


def test_fresh_partitions_and_all_exclusions():
    driver.validate()
    manifest = {
        "protocol": driver.SHA,
        "raw_sha256": "new",
        "checks": {"protected_overlaps": 0},
        "history": {
            "additional_exclusions": copy.deepcopy(driver.PLAN["additional_exclusions"])
        },
        "partitions": {
            k: {
                **driver.PART[k],
                "retained": driver.PART[k].get("decisions", 32768),
                "counts": {"kept": driver.PART[k]["games"]},
            }
            for k in ("test", "validation", "train")
        },
        "development_plays": 100,
    }
    driver.check_split(manifest)
    manifest["checks"]["protected_overlaps"] = 1
    with pytest.raises(ValueError, match="partition"):
        driver.check_split(manifest)
    manifest["checks"]["protected_overlaps"] = 0
    manifest["history"]["additional_exclusions"]["suite-contact-replay-03/roots.bin"][
        "records"
    ] -= 1
    with pytest.raises(ValueError, match="historical exclusions"):
        driver.check_split(manifest)


def test_predecessors_and_single_slot(tmp_path, monkeypatch):
    q = driver.protocol.queue
    monkeypatch.setattr(q, "DATABASE", tmp_path / "test.sqlite")
    monkeypatch.setattr(driver.protocol, "LOG", tmp_path)
    monkeypatch.setattr(driver.protocol, "inputs", lambda: None)
    for phase in ("labels", "review"):
        with pytest.raises(ValueError, match="predecessor"):
            driver.launch(phase)
    monkeypatch.setattr(driver.history, "checked_inputs", lambda run: {})
    monkeypatch.setattr(driver.protocol.suite_fit, "other_work", lambda: True)
    with pytest.raises(ValueError, match="busy"):
        driver.launch("splits")
    assert not list(tmp_path.glob("suite-contact-*-04"))


def test_fixed_margins_and_only_pair_mass_changes():
    assert targets.margins(10, -20) == (10, 5, -5)
    assert targets.margins(10, -10) == (10, 5, 0)
    x = targets.distributions([0.010, 0.006, 0.0], 2, -20)
    broad = np.exp(np.array([0.010, 0.006, 0]) / 0.020)
    np.testing.assert_allclose(x[0, :3], broad / broad.sum())
    assert np.all(x[:, 1] == x[0, 1])
    assert np.all(x[:, 3] == 0)
    np.testing.assert_allclose(x.sum(axis=1), 1)
    np.testing.assert_allclose(np.log(x[:, 0] / x[:, 2]) * 20, [10, 5, -5])
    tie = targets.distributions([0.010, 0], 1, -10)
    assert tie[2, 0] == tie[2, 1]
    positive = targets.distributions([0.010, 0], 1, 30)
    np.testing.assert_array_equal(positive[1], positive[2])
    original = targets.distributions([0.010, 0], 1)
    assert np.array_equal(original[0], original[1]) and np.array_equal(
        original[1], original[2]
    )


def test_grouped_se_includes_empty_games():
    values = [1.0, 1.0, -2.0]
    # Two decisions in game zero. The fourth game and game two contribute zero.
    estimate = targets.estimate([0, 0, 1], values, games=4)
    assert estimate["mean"] == 0
    assert estimate["se"] == pytest.approx(math.sqrt((4 / 3) * (2**2 + (-2) ** 2)) / 3)
    with pytest.raises(ValueError, match="split"):
        targets.estimate([0, 0, 4], values, games=4)


def test_control_tie_cannot_pass_even_if_teacher_loses():
    sample = [{"game": i, "gap_mEq": 10} for i in range(4096, 4100)]
    result = targets.gate(sample, [20] * 4, [0] * 4)
    assert result["log_loss_nats"]["guarded_minus_broad"]["ci95"][1] < 0
    assert result["log_loss_nats"]["guarded_minus_softened"]["ci95"][1] == 0
    assert not result["advance"]
    with pytest.raises(ValueError, match="Empty"):
        targets.gate([], [], [])


def test_check_block_can_change_decision_but_never_targets(tmp_path):
    sample = [{"game": i, "turn": 1, "gap_mEq": 10.0} for i in range(4096, 4100)]

    def write(block, score):
        driver.labels.write_rows(
            tmp_path / block, ([r["game"], r["turn"], [score] * 32] for r in sample)
        )

    write("block-a.jsonl", -0.020)
    values = review.target_inputs(tmp_path, sample)
    assert set(values.values()) == {-20}
    write("block-b.jsonl", -0.005)
    passed = review.evaluate(tmp_path, sample)
    assert passed["advance"] and passed["guarded_reversals"] == len(sample)
    write("block-b.jsonl", 0.020)
    assert not review.evaluate(tmp_path, sample)["advance"]
    assert values == review.target_inputs(tmp_path, sample)
    with pytest.raises(ValueError, match="identity"):
        review.evaluate(tmp_path, list(reversed(sample)))
    with pytest.raises(ValueError, match="block"):
        targets.block_mean([0.0] * 31)
    with pytest.raises(ValueError, match="block"):
        targets.block_mean([float("nan")] * 32)


def test_all_64_trials_use_contact04_seeds(monkeypatch):
    item = {"game": 4300, "turn": 1}
    calls = []

    def mock_trial(row, i, packet, namespace):
        calls.append(driver.paired.seed(row, i, namespace))
        return float(i)

    monkeypatch.setattr(driver.paired, "trial", mock_trial)
    key, a, b, _ = review.simulate(item)
    assert key == (4300, 1) and a == list(range(32)) and b == list(range(32, 64))
    assert calls == [
        int.from_bytes(
            hashlib.sha256(
                f"suite-contact-04/rollout/4300/1/{i}".encode("ascii")
            ).digest(),
            "little",
        )
        for i in range(64)
    ]


def training_row(game, scores, parent):
    return {
        "game": game,
        "turn": 1,
        "player": 1,
        "seed": driver.RUN.seed_base + game,
        "slot": 1,
        "exact": False,
        "eq": scores,
        "parent": parent,
        "candidates": [[i] for i in range(len(scores))],
    }


def test_ordered_bank_parent_outside_top_four_ties_and_tampering(tmp_path):
    path = tmp_path / "train.jsonl"
    rows = [
        training_row(4096, [0, 0.010, 0.009, 0.006, 0.003], 0),
        training_row(4097, [0.010, 0.010], 1),
        training_row(4098, [0, 0.005], 0),
    ]
    driver.labels.write_rows(path, rows)
    eligible, sample = driver.paired.choose(iter(rows), driver.RUN)
    assert eligible == 2
    assert (eligible, sample) == audit.independent_sample(path, size=3)
    first = {(4096, 1): -20.0, (4098, 1): 10.0}
    bank = targets.bank(path, first, size=3)
    assert bank["indices"].tolist() == [[1, 2, 3, 0], [0, 1, -1, -1], [1, 0, -1, -1]]
    assert bank["parent"].tolist() == [3, 1, 1]
    audit.check_bank(bank, path, first, 8, size=3)
    bank["targets"][0, 2] = bank["targets"][0, 0]
    with pytest.raises(AssertionError):
        audit.check_bank(bank, path, first, 8, size=3)
    with pytest.raises(ValueError, match="Unknown reviewed"):
        targets.bank(path, {(5000, 2): 0.0}, size=3)
    rows[0]["game"] = 10
    driver.labels.write_rows(path, rows)
    with pytest.raises(ValueError, match="source"):
        audit.independent_sample(path, size=3)
    with pytest.raises(ValueError, match="identity"):
        targets.bank(path, first, size=3)


def test_bad_loss_or_gate_is_detected():
    sample = [{"game": 4096, "gap_mEq": 10.0}, {"game": 4096, "gap_mEq": 5.0}]
    a = [[-0.020] * 32, [-0.010] * 32]
    b = [[-0.005] * 32, [-0.004] * 32]
    gate = targets.gate(sample, [-20, -10], [-5, -4])
    audit.check_losses(sample, a, b, gate)
    gate["advance"] = not gate["advance"]
    with pytest.raises(ValueError, match="decision"):
        audit.check_losses(sample, a, b, gate)
    with pytest.raises(ValueError, match="shape"):
        audit.check_losses(sample, a, b[:1], gate)


@pytest.mark.parametrize("second,passed", [(-0.005, True), (0.020, False)])
def test_end_to_end_gate_and_freeze(tmp_path, monkeypatch, second, passed):
    from functools import partial

    rows = [training_row(game, [0.010, 0], 1) for game in range(4096, 4100)]
    samples = tmp_path / "labels"
    samples.mkdir()
    digest = driver.labels.write_rows(samples / "train.jsonl", rows)
    graded = {
        "files": {"train.jsonl": digest},
        "counts": {"train": 4, "shortlist": 8},
        "bank_sha256": "bank",
    }
    monkeypatch.setattr(review.teacher, "development", lambda run: (tmp_path, {}))
    monkeypatch.setattr(review.teacher, "completed", lambda run: (samples, graded))
    monkeypatch.setattr(review.paired, "guard", lambda *args: set())
    monkeypatch.setattr(review.paired, "recurrences", lambda *args: {})
    monkeypatch.setattr(targets, "bank", partial(targets.bank, size=4))
    monkeypatch.setattr(audit, "check_bank", partial(audit.check_bank, size=4))
    monkeypatch.setattr(
        audit, "independent_sample", partial(audit.independent_sample, size=4)
    )

    def trials(out, sample, deadline):
        assert list(review.data.rows(out / "selected.jsonl")) == sample
        for f, value in zip(review.BLOCKS, [-0.020, second], strict=True):
            driver.labels.write_rows(
                out / f, ([r["game"], r["turn"], [value] * 32] for r in sample)
            )
        (out / "roots.bin").write_bytes(bytes(review.replay.ROOT_ROLL.size))

    monkeypatch.setattr(review, "write_trials", trials)
    result = review.run(tmp_path, float("inf"))
    assert result["advance"] is passed
    folder = tmp_path / "training"
    assert folder.exists() is passed
    if not passed:
        assert "training" not in result
        return
    receipt = result["training"]
    path = folder / "manifest.json"
    manifest = driver.study.load(path, receipt["manifest_sha256"])
    assert manifest["target_block_sha256"] == result["files"]["block-a.jsonl"]
    assert result["files"]["block-b.jsonl"] not in str(manifest)
    payload = driver.study.checked(folder / "targets.npz", manifest["targets_sha256"])
    for f in (path, payload):
        assert not f.stat().st_mode & 0o222
    with np.load(payload, allow_pickle=False) as bank:
        assert bank["targets"].shape == (4, 3, 4)
        assert np.all(bank["targets"][:, 2, 0] < 0.5)
        assert np.all(bank["mask"][:, 2:] == 0)
