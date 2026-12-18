"""Synthetic tests for the Contact 04 fit and two-stage strength comparison."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    import suite04_fit as fit
    import suite04_play as games
    import suite04_targets as targets
    import suite_fit_train as train
finally:
    sys.path.pop(0)


def test_frozen_rank_target_changes_only_the_pair_gradient():
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    raw = mx.array([[[0.0, -2.0, -4.0, -2.0, -4.0]] * 4])
    prior = mx.sigmoid(raw)
    scores = [0.010, 0.006, 0]
    probs = targets.distributions(scores, 2, -20.0)

    def gradient(target):
        def loss(x):
            return train.distill.objective(
                mx,
                nn,
                x,
                prior,
                prior,
                mx.array([[*scores, 3.0]]),
                mx.array([[True, True, True, False]]),
                mx.ones((1,)),
                rank_target=target,
            )

        return np.array(mx.grad(loss)(raw))[0]

    broad, soft, guarded = [gradient(mx.array([p.tolist()])) for p in probs]
    np.testing.assert_allclose(broad, gradient(None), atol=1e-7)
    np.testing.assert_array_equal(soft[3], 0)
    np.testing.assert_array_equal(guarded[3], 0)
    np.testing.assert_array_equal(soft[1], guarded[1])
    assert soft[0, 0] > soft[2, 0] and guarded[0, 0] < guarded[2, 0]


def test_shortlists_follow_frozen_id_order_and_unit_weights(tmp_path):
    train_path = tmp_path / "train.jsonl"
    row = {
        "game": 4096,
        "turn": 1,
        "slot": 2,
        "exact": False,
        "eq": [0, 0.010],
        "parent": 0,
        "teacher": [[0] * 5, [1] * 5],
        "candidates": [[1], [2]],
    }
    fit.labels.write_rows(train_path, [row])
    bank = targets.bank(train_path, {(4096, 1): -20.0}, size=1)
    for attempt in range(2):
        dest = tmp_path / str(attempt)
        dest.mkdir()
        bank["identity"][0, 0] += attempt
        path = dest / "targets.npz"
        np.savez(path, **bank)
        info = {
            "arms": list(fit.ARMS),
            "protocol_sha256": fit.RUN.sha,
            "shuffle_sha256": fit.FIT["shuffle_sha256"],
            "rank_weight": 1,
            "targets_sha256": fit.study.digest(path),
            "train_sha256": fit.study.digest(train_path),
            "rows": 1,
            "plays": 2,
        }
        manifest = dest / "manifest.json"
        fit.labels.write_json(manifest, info)
        info["manifest_sha256"] = fit.study.digest(manifest)
        path.chmod(0o400)
        manifest.chmod(0o400)
        if attempt:
            with pytest.raises(ValueError, match="identity"):
                fit.training(train_path, dest, info)
        else:
            rows, views = fit.training(train_path, dest, info)
            assert rows[0]["parent"] == 1
            assert rows[0]["teacher"] == [[1] * 5, [0] * 5]
            assert rows[0]["weights"] == dict.fromkeys(fit.ARMS, 1)
            for i, arm in enumerate(fit.ARMS):
                np.testing.assert_array_equal(views[arm], bank["targets"][:, i])
                assert not views[arm].flags.writeable


def test_all_four_epochs_and_coverage_required():
    counts = {"validation": 8192, "validation_plays": 170378}
    curve = [
        {
            "arm": a,
            "epoch": e,
            "seed": 1346709,
            "visits": 65536,
            "updates": 256,
            "pr": 0.8 + e / 100,
            "loss": 0.5,
            "probability_rmse": 0.01,
            "decisions": 8192,
            "plays": 170378,
        }
        for a in fit.ARMS
        for e in range(1, 5)
    ]
    result = {
        "selected": {r["arm"]: dict(r) for r in curve if r["epoch"] == 4},
        "active_seconds": dict.fromkeys(fit.ARMS, 10),
    }
    fit.check_budget(curve, result, counts)
    for key in ("seed", "updates", "plays", "visits", "decisions"):
        with pytest.raises(ValueError):
            fit.check_budget([{**curve[0], key: 1}, *curve[1:]], result, counts)
    result["selected"]["guarded"] = curve[-2]
    with pytest.raises(ValueError, match="fourth epoch"):
        fit.check_budget(curve, result, counts)


def test_validation_includes_agreements_and_paired_differences(monkeypatch):
    monkeypatch.setitem(
        fit.driver.PART, "validation", {"first": 3072, "games": 2, "decisions": 4}
    )
    rows = [
        {"game": g, "seed": fit.RUN.seed_base + g, "parent": 0, "eq": [0, 0.01]}
        for g in (3072, 3072, 3072, 3073)
    ]
    picks = {
        "parent": [0] * 4,
        "broad": [1, 0, 0, 1],
        "softened": [0, 1, 1, 1],
        "guarded": [1] * 4,
    }
    estimates = fit.validation(rows, picks)["all"]
    assert estimates["parent"]["pr"] == 5
    assert estimates["broad"]["pr"] == 2.5
    assert estimates["guarded-softened"]["pr"] == -1.25
    assert estimates["guarded-softened"]["disagreements"] == 1
    assert estimates["guarded-softened"]["ci95"] == pytest.approx([-5 / 3, 0])
    with pytest.raises(ValueError, match="source"):
        fit.validation(rows, {**picks, "parent": [1] * 4})


def test_per_stage_pair_schedule_and_common_parent(tmp_path):
    plan = games.play.comparison(fit.RUN)
    assert plan["primary"] == "guarded minus softened against common parent"
    assert len({d["pair_seeds_sha256"] for d in plan["stages"].values()}) == 2
    for stage, seed in (("development", 13487903), ("tier1", 13487904)):
        for arm in fit.ARMS:
            args = games.play.arguments(tmp_path, tmp_path, arm, stage, fit.RUN)
            for flag, value in (
                ("--seed", seed),
                ("--pairs", 5000),
                ("--side1", tmp_path / (arm + ".pt")),
                ("--side2", tmp_path / "parent.pt"),
                ("--reference", tmp_path / "reference.pt"),
            ):
                assert args[args.index(flag) + 1] == str(value)


def test_no_guard_claim_without_both_gates_and_positive_fresh_lower_bound():
    scores = {a: {"healthy": True, "tier1": True} for a in fit.ARMS}
    values = {
        a: {"raw": np.zeros(4), "adjusted": np.full(4, i * 0.002)}
        for i, a in enumerate(fit.ARMS)
    }
    assert games.summarize(scores, values, fit.ARMS)["guard_advantage"]
    assert not games.summarize(scores, values, ["broad"])["guard_advantage"]
    values["guarded"] = values["softened"]
    assert not games.summarize(scores, values, fit.ARMS)["guard_advantage"]
    assert "guard_advantage" not in games.summarize(scores, values)
    scores["softened"]["healthy"] = False
    with pytest.raises(ValueError, match="healthy"):
        games.summarize(scores, values)


def test_sealed_tier_requires_three_verified_results(tmp_path, monkeypatch):
    spec = {"models": {"parent.pt": "digest"}, "comparison": {}}
    scores = {
        a: {"healthy": True, "tier1": a == "guarded", "pairs_sha256": a}
        for a in fit.ARMS
    }
    values = {a: {"raw": np.zeros(4), "adjusted": np.zeros(4)} for a in fit.ARMS}
    record = {"freeze_sha256": "freeze", "passers": []}
    monkeypatch.setattr(
        games.protocol, "previous", lambda phase, run: (tmp_path, record)
    )
    monkeypatch.setattr(games, "earlier", lambda *a: (scores, values))
    with pytest.raises(ValueError, match="sealed"):
        games.qualified(spec, "freeze")
    record.update(games.summarize(scores, values))
    path = tmp_path / "qualification.json"
    fit.labels.write_json(path, games.gate(spec, "freeze", scores))
    record["qualification_sha256"] = fit.study.digest(path)
    assert games.qualified(spec, "freeze") == ["guarded"]
    scores["softened"]["pairs_sha256"] = "changed"
    with pytest.raises(ValueError, match="changed"):
        games.qualified(spec, "freeze")
