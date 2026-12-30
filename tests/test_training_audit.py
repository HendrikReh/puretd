"""Synthetic-only target, sampling, dice and regime preflight tests."""

import json
from pathlib import Path

import numpy as np
import pytest

from model import TDNetwork
from tools import bank_split, distill
from tools.training_audit import (
    check_rolls, check_targets, check_weights, observe_round, require_coverage, regimes,
)
from train_prob5 import _DICE_OUTCOMES


@pytest.mark.parametrize("p", [[.5, .6, 0, 0, 0], [.5, .2, .4, .4, 0],
                               [.7, 0, 0, .4, 0], [.3, .1, 0, .1, .2], [np.nan, 0, 0, 0, 0]])
def test_invalid_probabilities(p):
    with pytest.raises(ValueError):
        check_targets([p], "prob5")


def test_units_perspective_and_weights():
    with pytest.raises(ValueError, match="perspective"):
        check_targets([[.9, .2, .1, 0, 0]], "prob5", mover_equity=[1.1])
    check_targets([[.9, .2, .1, 0, 0]], "prob5", mover_equity=[-1.1])
    for unit, bad in [("equity", 3.2), ("probability", -1), ("equity", np.inf)]:
        with pytest.raises(ValueError):
            check_targets([bad], unit)
    for weights in ([0, 0], [-1, 1], [1, np.nan]):
        with pytest.raises(ValueError, match="training"):
            check_weights(weights, "training")
    check_rolls(_DICE_OUTCOMES)
    with pytest.raises(ValueError, match="21 unordered"):
        check_rolls([(d, 1/21) for d, _ in _DICE_OUTCOMES])


def test_frozen_support_before_teacher(tmp_path, monkeypatch):
    file = Path(__file__).parents[1] / "experiments/suite/synthetic-games-v1.json"
    manifest = json.loads(file.read_text())
    mode = "cubeless-money"
    path = tmp_path / "bank.npz"
    bank_split.prepare(manifest, mode, "roots", path)
    teacher = tmp_path / "teacher.pt"
    TDNetwork(hidden_sizes=[4], output_mode="equity").save(str(teacher))
    catalogue = tmp_path / "ids.json"
    catalogue.write_text("[]")
    plan = dict(mode=mode, scope="narrow", minimum={"bar": 1})
    rules = tmp_path / "plan.json"
    rules.write_text(json.dumps(plan))
    out = tmp_path / "student.pt"
    args = ["--teacher", str(teacher), "--rows", str(path), "--hidden", "4", "--epochs", "1",
            "--device", "cpu", "--split-manifest", str(file), "--protected", str(catalogue),
            "--split-sha256", bank_split.digest(manifest), "--coverage-plan", str(rules), "--out", str(out)]
    with monkeypatch.context() as m:
        m.setattr(distill, "teacher_labels", lambda *a: pytest.fail("teacher queried before preflight"))
        with pytest.raises(ValueError, match="bar support"):
            distill.main(args)
    assert not out.exists()
    plan["minimum"] = {"race": 1}
    rules.write_text(json.dumps(plan))
    result = distill.main(args)["bank_split"]["coverage"]
    assert result["plan"] == plan and result["counts"]["race"] == 1
    from model import load_model
    from tools.training_audit import verify_candidate

    tp = load_model(str(out))._train_params
    bank_digest = tp["bank_split"]["bank_sha256"]
    assert verify_candidate(tp, plan, bank_digest, bank_split.digest(manifest)) == result
    # Reusing a student from a different manifest must never certify the new split.
    stale = load_model(str(out))
    stale._train_params["bank_split"]["manifest_sha256"] = "other"
    prior = tmp_path / "prior.pt"
    stale.save(str(prior), train_params=stale._train_params)
    warm = tmp_path / "warm.pt"
    warm_args = [*args[:4], "--resume", str(prior), *args[6:-1], str(warm)]
    result_warm = distill.main(warm_args)["bank_split"]
    assert result_warm["status"] == "unverified-warm-start"
    with pytest.raises(ValueError, match="mismatched"):
        verify_candidate(load_model(str(warm))._train_params, plan, result_warm["bank_sha256"],
                         bank_split.digest(manifest))
    with pytest.raises(ValueError, match="thresholds"):
        verify_candidate(tp, dict(plan, minimum={"race": 3}), bank_digest, bank_split.digest(manifest))
    with pytest.raises(ValueError, match="mismatched"):
        verify_candidate(tp, plan, "stale", bank_split.digest(manifest))
    with pytest.raises(ValueError, match="Missing full"):
        require_coverage(result["counts"], dict(plan, scope="full"), mode)


def test_bounded_arena_reads_only_live_rows_and_counts_bearoff():
    x = np.zeros((300, 200), dtype=np.float32)
    x[:, 0] = x[:, 98+23*4] = x[:, 196] = 1
    x[0] = np.nan
    y = np.zeros(300)
    y[0] = np.nan
    params = {}
    counts = observe_round([x], [y], np.arange(1, 300), "equity", params)
    assert counts["rows"] == counts["race"] == counts["bearoff"] == counts["centered"] == 256
    assert params["sampled_regimes"] == counts
    with pytest.raises(ValueError, match="targets"):
        observe_round([x], [y], None, "equity", {})
    with pytest.raises(ValueError, match="encodings"):
        regimes(x)


def test_blocked_game_and_jacoby_slices():
    from tools.suite_games import freeze
    # Synthetic blocked board only. Assign a new synthetic training identity.
    b = [0] * 26
    b[25] = 1
    b[23] = b[24] = -2
    turn = dict(source="cpu", game="blocked", trajectory="blocked", group="blocked",
                partition="train", turn=0, board=b, actor=0, dice=[1, 2],
                away=[0, 0], jacoby=True, crawford=False, cube=1, owner="centered")
    split = bank_split.BankSplit(freeze([turn], "blocked"))
    split.mode = "cubeful-money"
    rows = list(bank_split.frozen_rows(split.manifest, split.mode, "roots"))
    split.turns = [rows[0][2].encode()]
    plan = dict(scope="narrow", mode=split.mode, minimum=dict(forced_pass=1, bar=1, jacoby_on=1))
    from tools.training_audit import preflight
    report = preflight(split, np.stack([rows[0][3]]), np.array([0]), np.array([], dtype=int), None, plan)
    assert report["counts"]["bar"] == 1


@pytest.mark.parametrize("native", [False, True])
def test_actual_collectors_sample_training_rows(tmp_path, native):
    import train_batch
    import train_prob5
    import sys
    from unittest.mock import patch
    from c_api import puretd_py
    from model import load_model

    if native and puretd_py.ready_lib("neon"):
        pytest.skip("NEON shared library unavailable")
    for tool in (train_prob5, train_batch):
        model = tmp_path / (tool.__name__ + ".pt")
        metrics = tmp_path / (tool.__name__ + ".jsonl")
        args = [tool.__name__, "--hidden", "8", "--num-episodes", "3", "--episodes-per-round", "2",
                "--seed", "5", "--torch-seed", "1", "--workers", "1", "--device", "cpu",
                "--save", str(model), "--metrics-log", str(metrics)]
        if native:
            args.extend(["--c-collect", "--c-collect-backend", "neon"])
        else:
            args.append("--no-c-collect")
        if tool is train_batch:
            args.extend(["--game-mode", "cubeful-money"])
        with patch.object(sys, "argv", args):
            tool.main()
        events = [json.loads(line) for line in metrics.read_text().splitlines()]
        rounds = [e for e in events if e["event"] == "round" and e["pool_size"]]
        assert rounds
        assert all(e["sampled_regimes"]["rows"] == min(e["pool_size"], 256) for e in rounds)
        assert load_model(str(model))._train_params["sampled_regimes"]["rows"] == sum(
            e["sampled_regimes"]["rows"] for e in rounds)


def test_cubeful_teacher_needs_matching_rule():
    from types import SimpleNamespace
    path = Path(__file__).parents[1] / "experiments/suite/synthetic-games-v1.json"
    split = bank_split.BankSplit(json.loads(path.read_text()))
    split.mode = "cubeful-money"
    args = SimpleNamespace(resume=None, init_from=None, use_bank_targets=False)
    teacher = SimpleNamespace(_train_params={"jacoby": True})
    split.check_lineage({}, args, None, None, teacher, [0])
    teacher._train_params["jacoby"] = False
    with pytest.raises(ValueError, match="Jacoby"):
        split.check_lineage({}, args, None, None, teacher, [0])
    split.manifest["partitions"]["train"]["records"][0]["jacoby"] = False
    with pytest.raises(ValueError, match="Jacoby"):
        split.check_lineage({}, args, None, None, teacher, [0])


@pytest.mark.parametrize("zero", [0, 1])
def test_zero_weight_partition_cannot_claim_support(zero):
    from tools.training_audit import preflight
    weights = np.ones(2)
    weights[zero] = 0
    with pytest.raises(ValueError, match="training" if zero == 0 else "validation"):
        preflight(bank_split.BankSplit(None), np.zeros((2, 196)), np.array([0]),
                  np.array([1]), weights, None)
