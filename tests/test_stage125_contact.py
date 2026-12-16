"""Stage 12.5 keeps the previous checkpoint and replay sources immutable."""

import json

import pytest

from tools import stage125_contact as contact


def test_review_coverage_is_exact(monkeypatch):
    monkeypatch.setattr(contact, "REVIEWS", 2)
    a = {"rollout": [], "rollout_seed": 12580000}
    b = {"rollout": [], "rollout_seed": 12581000}
    assert list(contact.reviewed([a, {}, b])) == [a, {}, b]
    for wrong in [[a], [a, a], [b, dict(a, rollout_seed=5)]]:
        with pytest.raises(ValueError):
            list(contact.reviewed(wrong))


def test_repair_uses_pinned_parent_and_both_development_hashes(tmp_path):
    for name in ("selected.pt", "selected.bin", "valid.jsonl", "train.jsonl"):
        (tmp_path / name).write_text(name)

    def digest(name):
        return contact.fit.digest(tmp_path / name)

    parent = {
        "protocol": "stage12.4",
        "validation_improved": True,
        "export": digest("selected.bin"),
        "checkpoint": digest("selected.pt"),
    }
    (tmp_path / "fit.json").write_text(json.dumps(parent))
    settings = {
        "n_trials": 648,
        "truncation_depth": 10,
        "decision_ply": 1,
        "enable_vr": True,
        "cubeful_trial_moves": False,
    }
    cfg = {
        "protocol": "stage12.5",
        "targets": [1, 11],
        "reviewed": 320,
        "previous": digest("fit.json"),
        "checkpoint": parent["checkpoint"],
        "parent": parent["export"],
        "valid": digest("valid.jsonl"),
        "train": digest("train.jsonl"),
        "rollouts": {"config": settings},
    }
    contact.validate_spec(cfg, tmp_path, tmp_path)
    for wrong in [
        dict(cfg, valid=cfg["train"]),
        dict(cfg, parent="bad"),
        dict(cfg, targets=[1, 10]),
        dict(cfg, reviewed=1),
        dict(cfg, rollouts={"config": dict(settings, cubeful_trial_moves=True)}),
    ]:
        with pytest.raises(ValueError):
            contact.validate_spec(wrong, tmp_path, tmp_path)
    (tmp_path / "selected.pt").write_text("different")
    with pytest.raises(ValueError):
        contact.validate_spec(cfg, tmp_path, tmp_path)


def test_checkpoint_selection_breaks_pr_ties_by_probability_drift(monkeypatch):
    monkeypatch.setattr(contact, "SEEDS", [1, 2])

    def train(parent, training, valid, seed, epochs):
        for epoch in range(1, epochs + 1):
            yield [seed, epoch], {"pr": 1 / epoch, "probability_rmse": 1 / seed}

    monkeypatch.setattr(contact.d, "train", train)
    best, stats, curve = contact.fit_candidate(None, (None, None))
    assert best == [2, contact.EPOCHS]
    assert stats["pr"] == 1 / contact.EPOCHS
    assert len(curve) == 2 * contact.EPOCHS
