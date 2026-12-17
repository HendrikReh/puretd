"""Exercise archive and attribution checks on synthetic data only."""

import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    import suite03_diagnose as driver
    import suite_audit_diagnosis_03 as audit
    import suite_continuation as continuation
    import suite_replay as replay
finally:
    sys.path.pop(0)


@pytest.mark.parametrize(
    "stage,decision", [("tier1", "stop"), ("development", "continue")]
)
def test_archive_rejects_independent_or_advanced_results(monkeypatch, stage, decision):
    monkeypatch.setattr(driver.protocol, "inputs", lambda: None)
    monkeypatch.setattr(driver.driver, "validate", lambda: None)
    monkeypatch.setattr(
        driver.play,
        "frozen",
        lambda run: (None, {"comparison": {"stages": {"development": {}}}}, "sha"),
    )
    monkeypatch.setattr(
        driver.study, "load", lambda *args: {"stage": stage, "decision": decision}
    )
    with pytest.raises(ValueError, match="stopped development"):
        driver.archives()


def test_no_diagnosis_receipt_on_failed_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(driver.protocol, "LOG", tmp_path)
    monkeypatch.setattr(driver.protocol.queue, "DATABASE", tmp_path / "test.sqlite")
    monkeypatch.setattr(driver.protocol.suite_fit, "other_work", lambda: False)

    def failed(*args):
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        driver.protocol.run("continuation", 1, {}, failed, experiment=driver.RUN)
    with pytest.raises(ValueError, match="Wrong archive"):
        driver.receipt("continuation", "stop")


def test_correct_development_seed_and_unique_continuations():
    seed = driver.RUN.plan["paired_games"]["development"]["seed"]
    pair = 17
    rng = random.Random(replay.pair_seed(seed, pair))
    state, _ = replay.opening_roll(rng)
    for _ in range(3):
        dice = [rng.randint(1, 6), rng.randint(1, 6)]
    namespace = driver.RUN.run_id("continuation")

    def draw(rep, name=namespace):
        return continuation.stream(
            pair, 1 - state.turn, 3, rep, dice, seed, name
        ).getstate()

    assert draw(0) == rng.getstate()
    assert draw(1) != draw(1, continuation.NAMESPACE)
    assert len({draw(i) for i in range(9)}) == 9


def changes():
    row = {
        "pair": 0,
        "leg": 0,
        "turn": 7,
        "slot": 1,
        "board": [2],
        "dice": [2, 2],
        "candidate": [1],
        "parent": [0],
        "gnubg": 0.01,
        "tachi": 0.02,
    }
    return [
        dict(row, arm="broad"),
        dict(row, arm="targeted"),
        dict(row, arm="targeted", turn=9, slot=0, gnubg=-0.02, tachi=0),
    ]


def test_paired_contributions_keep_zeros_and_shared_changes_cancel():
    d = np.zeros((3, 9, 2))
    d[:2, 0, 1] = 0.004
    d[:2, 1:, 1] = 0.008
    d[2, 0, 1] = -0.012
    d[2, 1:, 1] = -0.004
    groups = audit.contributions(changes(), d, 2)
    assert groups["all"]["broad"]["original"]["mean_mEq"] == 1
    assert groups["all"]["targeted"]["original"]["mean_mEq"] == -2
    assert groups["all"]["targeted"]["additional"]["mean_mEq"] == 1
    assert groups["shared"]["targeted_minus_broad"]["additional"]["se_mEq"] == 0
    assert groups["all"]["targeted_minus_broad"]["original"]["mean_mEq"] == -3
    assert groups["ordinary"]["targeted"]["gnubg"]["mean_mEq"] == 2.5
    assert groups["race"] == groups["mixed_or_tied"]
    assert groups["both_favor"] == groups["shared"]
    assert groups["slot1_early"] == groups["shared"]
    assert "slot1_later" in audit.change_groups(
        {"slot": 1, "turn": 20, "gnubg": 0, "tachi": 0}, False
    )
    assert "slot1_early" not in audit.change_groups(
        {"slot": 0, "turn": 19, "gnubg": 0, "tachi": 0}, False
    )


def test_invalid_or_misaligned_changes_fail():
    rows = changes()
    d = np.zeros((3, 9, 2))
    with pytest.raises(ValueError, match="Incomplete"):
        audit.contributions(rows, d[:, :-1], 2)
    with pytest.raises(ValueError, match="duplicate"):
        audit.contributions([rows[0], rows[0], rows[2]], d, 2)
    d[0, 0, 1] = 1
    with pytest.raises(ValueError, match="cancel"):
        audit.contributions(rows, d, 2)
    d[1, 0, 1] = float("nan")
    with pytest.raises(ValueError, match="Incomplete"):
        audit.contributions(rows, d, 2)


def test_training_only_review_keeps_trial_halves_and_units_separate():
    scores = np.zeros((3, 64))
    scores[:, :32] = np.array([[-0.020], [0.012], [0.001]])
    scores[:, 32:] = np.array([[-0.005], [0.014], [0.003]])
    teacher = np.full(3, 10.0)
    groups = audit.review_transfer(scores, teacher, np.array([0, 0, 1]), 3)
    assert groups["negative_first"]["first_mEq"]["mean"] == pytest.approx(-20)
    assert groups["negative_first"]["second_mEq"]["mean"] == pytest.approx(-5)
    assert groups["negative_first"]["guarded_reversals"] == 1
    assert groups["negative_first"]["guarded_minus_softened"]["mean"] < 0
    assert groups["confirmed_first"]["guarded_minus_softened"]["mean"] == 0
    assert groups["other_first"]["count"] == 1
    assert groups["all"]["source_games"] == 2
    with pytest.raises(ValueError, match="Invalid training"):
        audit.review_transfer(scores, teacher, np.array([0, 1, -1]), 3)
    with pytest.raises(ValueError, match="Invalid training"):
        audit.review_transfer(scores[:, :63], teacher, np.array([0, 0, 1]), 3)


def test_contact04_proposal_cost_and_input_pins():
    import hashlib
    import json

    from suite_contact import SUITE, digest, orders

    config = json.loads((SUITE / "suite-contact-04.json").read_text())
    assert config["status"] == "proposed"
    assert config["previous_protocol_sha256"] == driver.RUN.sha
    for name, expected in config["evidence"].items():
        assert digest(SUITE / name) == expected
    assert config["pinned_inputs"] == driver.RUN.plan["pinned_inputs"]
    for k, v in driver.RUN.plan["additional_exclusions"].items():
        assert config["additional_exclusions"][k] == v
    result = json.loads((SUITE / "suite-contact-diagnosis-03.json").read_text())
    for name, item in result["records"].items():
        if "roots" in item:
            archive = config["additional_exclusions"][name + "/roots.bin"]
            assert archive == {
                "sha256": item["files"]["roots.bin"],
                "bytes_per_record": 28,
                "records": item["roots"],
            }
    review = config["review"]
    assert review["target_trials_inclusive"] == [0, 31]
    assert review["check_trials_inclusive"] == [32, 63]
    assert (
        review["maximum_changes"] * review["paired_trials"]
        == review["max_paired_trials"]
        == 393216
    )
    assert review["max_trial_plays"] == 2 * review["max_paired_trials"]
    fit = config["fit"]
    assert fit["arms"] == ["broad", "softened", "guarded"]
    assert fit["epochs"] == fit["selected_epoch"] == 4
    n = config["partition"]["train"]["decisions"]
    permutations = list(orders(fit["order_seed"], n))
    assert (
        hashlib.sha256(b"".join(x.tobytes() for x in permutations)).hexdigest()
        == fit["shuffle_sha256"]
    )
    assert (
        n * len(permutations)
        == fit["visits_per_arm"]
        == fit["updates_per_arm"] * fit["batch"]
    )
    games = config["paired_games"]
    assert all(games[stage]["pairs"] == 5000 for stage in ("development", "tier1"))
    seeds = {
        p[s]["seed"]
        for p in (games, driver.RUN.plan["paired_games"])
        for s in ("development", "tier1")
    }
    assert len(seeds) == 4
    assert games["minimum_mean_mEq"] == 1.5
