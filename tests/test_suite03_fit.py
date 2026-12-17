"""Check the Contact 03 checkpoint and game boundaries without any private data."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    import suite03_fit as fit
    import suite03_play as games
finally:
    sys.path.pop(0)


def test_fourth_epoch_selected_even_if_an_earlier_score_is_better():
    curve = [
        {
            "arm": arm,
            "seed": 1336709,
            "epoch": epoch,
            "visits": 65536,
            "updates": 256,
            "pr": 0.8 + epoch / 100,
            "loss": 0.5,
            "probability_rmse": 0.001,
        }
        for arm in fit.ARMS
        for epoch in range(1, 5)
    ]
    selected = {r["arm"]: dict(r) for r in curve if r["epoch"] == 4}
    fit.check_curve(curve, selected)
    with pytest.raises(ValueError, match="fourth epoch"):
        fit.check_curve(curve, {**selected, "broad": curve[0]})
    for key in ("seed", "visits", "updates"):
        with pytest.raises(ValueError, match="Unexpected epoch"):
            fit.check_curve([{**curve[0], key: 1}, *curve[1:]], selected)


def test_matched_comparison_separates_development_and_independent_dice(tmp_path):
    plans = games.play.comparison(fit.RUN)["stages"]
    assert (
        plans["development"]["pair_seeds_sha256"] != plans["tier1"]["pair_seeds_sha256"]
    )
    for stage, seed in (("development", 13387903), ("tier1", 13387904)):
        for arm in fit.ARMS:
            args = games.play.arguments(tmp_path, tmp_path, arm, stage, fit.RUN)
            assert args[args.index("--side1") + 1] == str(tmp_path / (arm + ".pt"))
            assert args[args.index("--side2") + 1] == str(tmp_path / "parent.pt")
            assert args[args.index("--reference") + 1] == str(tmp_path / "reference.pt")
            assert args[args.index("--seed") + 1] == str(seed)
            assert args[args.index("--pairs") + 1] == "5000"
            assert "--single-pass" in args
            assert plans[stage]["strength"]["plies"] == [0, 0]
    with pytest.raises(ValueError, match="Repeated dice"):
        plan = fit.RUN.plan
        paired = plan["paired_games"]
        repeated = {**plan, "paired_games": {**paired, "tier1": paired["development"]}}
        games.play.comparison(fit.protocol.Experiment(repeated, "fake", "test"))


def test_tier1_never_launches_without_successful_development(monkeypatch, tmp_path):
    monkeypatch.setattr(games.protocol, "inputs", lambda: None)
    monkeypatch.setattr(games.play, "frozen", lambda run: (tmp_path, {}, "hash"))
    monkeypatch.setattr(
        games.protocol,
        "previous",
        lambda phase, run: (tmp_path, {"freeze_sha256": "hash", "passers": []}),
    )
    monkeypatch.setattr(
        games.protocol, "run", lambda *a, **kw: pytest.fail("Unexpected reservation")
    )
    with pytest.raises(ValueError, match="sealed"):
        games.play.screen("tier1", "broad", experiment=fit.RUN)


def test_second_freeze_detects_altered_settings(tmp_path):
    spec = {
        "comparison": games.play.comparison(fit.RUN),
        "models": {"broad.bin": "first"},
    }
    receipt = {
        "freeze_sha256": "hash",
        "passers": ["targeted"],
        "scores": {"pairs_sha256": "second"},
    }
    gate = {
        **spec,
        "freeze_sha256": "hash",
        "passers": ["targeted"],
        "targeted": "second",
        "broad": "first",
    }
    path = tmp_path / "qualification.json"
    fit.labels.write_json(path, gate)
    receipt["qualification_sha256"] = fit.study.digest(path)
    assert games.play.qualification(tmp_path, receipt, "hash", spec) == gate
    with pytest.raises(ValueError, match="mismatch"):
        games.play.qualification(tmp_path, receipt, "hash", {**spec, "models": {}})
    path.write_text("{}")
    with pytest.raises(ValueError, match="Digest"):
        games.play.qualification(tmp_path, receipt, "hash", spec)


def test_frozen_model_hashes_and_epoch_are_mandatory(tmp_path, monkeypatch):
    folder = tmp_path / "models"
    folder.mkdir()
    names = [
        "parent.pt",
        "parent.bin",
        "reference.pt",
        "targeted.pt",
        "targeted.bin",
        "broad.pt",
        "broad.bin",
    ]
    for name in names:
        (folder / name).write_text(name)
    hashes = {name: fit.study.digest(folder / name) for name in names}
    arms = {
        arm: {
            "arm": arm,
            "protocol": fit.RUN.name,
            "epoch": 4,
            "seed": 1336709,
            "export_sha256": hashes[arm + ".bin"],
            "checkpoint_sha256": hashes[arm + ".pt"],
        }
        for arm in fit.ARMS
    }
    monkeypatch.setattr(fit.teacher, "development", lambda run: (tmp_path, {}))
    monkeypatch.setattr(
        fit.protocol,
        "previous",
        lambda phase, run: (tmp_path, {"targeted": {}, "labels": {}}),
    )
    monkeypatch.setattr(
        fit.protocol,
        "PIN",
        {**fit.protocol.PIN, **{n.replace(".", "_"): hashes[n] for n in names[:3]}},
    )
    spec = {
        "protocol_sha256": fit.RUN.sha,
        "protocol": fit.RUN.name,
        "models": hashes,
        "arms": arms,
        "recipe": fit.RECIPE,
        "teacher": fit.study.PLAN["teacher"],
        "baseline": {},
        "split": {},
        "games": fit.RUN.plan["paired_games"],
        "referees": fit.RUN.plan["checker"],
        "labels": {},
        "artifacts": fit.protocol.FROZEN["artifacts"],
        "weights": {},
        "routing": fit.protocol.PIN["routing"],
        "comparison": fit.play.comparison(fit.RUN),
    }
    result = {"selected": arms, "baseline": {}}
    fit.play.check_freeze(tmp_path, spec, result, fit.RUN)
    arms["targeted"]["epoch"] = 3
    with pytest.raises(ValueError, match="selection"):
        fit.play.check_freeze(tmp_path, spec, result, fit.RUN)
    arms["targeted"]["epoch"] = 4
    (folder / "broad.bin").write_text("changed")
    with pytest.raises(ValueError, match="Digest"):
        fit.play.check_freeze(tmp_path, spec, result, fit.RUN)
