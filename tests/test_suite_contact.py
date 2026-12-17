"""Protocol invariants with synthetic marks and no access to the private bank."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    import suite_contact as study
finally:
    sys.path.pop(0)


def row(i=0, slot=8, gap=0.010):
    return {"game": 3712 + i, "turn": 1, "slot": slot, "eq": [0, gap], "parent": 0}


def blocks(item, gap=0.010):
    return [(s, gap, 0) for s in item.seeds]


def test_shortlist_stable_ties_and_parent_outside_top_four():
    decision = {**row(), "eq": [0, 0.02, 0.03, 0.01, 0.03, 0.03]}
    assert study.training_indices(decision) == [2, 4, 5, 0]
    assert study.training_indices(row()) == [1, 0]
    assert next(study.review_sample([decision])).expert == 2


@pytest.mark.parametrize(
    "bad",
    [
        {"game": 0},
        {"game": 3072},
        {"game": 3711},
        {"game": 7808},
        {"slot": 22},
        {"parent": -1},
        {"eq": [0, float("nan")]},
        {"eq": [0, 3.01]},
    ],
)
def test_review_rejects_non_training_or_invalid_labels(bad):
    with pytest.raises(ValueError):
        list(study.review_sample([{**row(), **bad}]))


def test_exact_gap_boundaries_and_duplicates():
    rows = [
        row(i, gap=g) for i, g in enumerate((0, 0.00499, 0.005, 0.07999, 0.080, 0.2))
    ]
    rows.append(row(6, slot=11))
    assert {r.game for r in study.review_sample(rows)} == {3714, 3715}
    with pytest.raises(ValueError):
        list(study.review_sample(rows + rows))


def test_review_is_per_slot_deterministic_without_reusing_streams():
    rows = [row(i, s) for i, s in enumerate([8] * 515 + [13] * 7 + [1] * 514)]
    reviews = list(study.review_sample(rows))
    assert reviews == list(study.review_sample(reversed(rows)))
    assert [sum(r.slot == s for r in reviews) for s in (8, 13, 1)] == [512, 7, 512]
    assert len({seed for r in reviews for seed in r.seeds}) == len(reviews) * 18


def test_paired_differences_not_independent_standard_errors():
    item = next(study.review_sample([row()]))
    paired = [
        (seed, x + 0.010, x)
        for seed, x in zip(item.seeds, [-0.5, 0.5] * 9, strict=True)
    ]
    assert study.confirmed(item, paired)
    assert not study.confirmed(item, [(s, a, -b) for s, a, b in paired])
    assert not study.confirmed(item, blocks(item, 0.00499))
    assert study.confirmed(item, blocks(item, 0.005))
    assert not study.confirmed(item, blocks(item, -0.020))
    for bad in (paired[:-1], list(reversed(paired)), blocks(item, float("inf"))):
        with pytest.raises(ValueError):
            study.confirmed(item, bad)


def test_same_decisions_and_total_weight(monkeypatch):
    rows = [row(i, s) for i, s in enumerate((1, 8, 13, 7, 8))]
    monkeypatch.setitem(study.PLAN["limits"], "trainable_decisions", len(rows))
    results = {
        r: blocks(r, 0.010 if r.game != 3716 else 0) for r in study.review_sample(rows)
    }
    a = study.ranking_weights(iter(rows), results)
    assert a["broad"] == [1] * 5
    assert a["targeted"] == pytest.approx([1.25, 1.25, 1.25, 0.625, 0.625])
    assert sum(a["targeted"]) == sum(a["broad"])
    with pytest.raises(ValueError, match="Incomplete"):
        study.ranking_weights(rows[:-1], results)
    with pytest.raises(ValueError, match="order"):
        study.ranking_weights(reversed(rows), results)
    with pytest.raises(ValueError, match="fixed review"):
        study.ranking_weights(rows, {})
    with pytest.raises(ValueError, match="no confirmed"):
        study.ranking_weights(rows, {r: blocks(r, 0) for r in results})


def test_pinned_input_coverage_requires_only_development(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    monkeypatch.setitem(study.SPLIT, "manifest_sha256", study.digest(manifest))
    for name in ("train", "valid"):
        path = tmp_path / (name + ".jsonl")
        with path.open("w") as out:
            for n in (1, 0):
                print(
                    json.dumps({"slot": 8, "candidates": [[0] * 25 + [n]] * 2}),
                    file=out,
                )
        monkeypatch.setitem(
            study.SPLIT["partitions"],
            name,
            {
                "sha256": study.digest(path),
                "contact_slots": {"8": 2},
                "retained": 2,
                "legal_alternatives": 4,
            },
        )
    assert study.coverage(tmp_path) == {
        "teacher_nonterminal": 4,
        "trainable_decisions": 1,
        "validation_nonterminal": 1,
        "exact_plays": 4,
        "train_shortlist_plays": 2,
    }
    (tmp_path / "train.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="Digest mismatch"):
        study.coverage(tmp_path)


def test_budget_uses_identical_orders_in_both_arms():
    counts = {"trainable_decisions": 79503}
    b = study.budget(counts)
    assert b["review_trial_plays_max"] == 1990656
    assert b["updates_per_arm"] == 311 * 4 * 3
    assert b["decision_visits_per_arm"] == 954036
    assert b["validation_plays_per_arm"] == 275832 * 12
    assert all(v == study.PLAN["limits"][k] for k, v in b.items())
    with pytest.raises(ValueError, match="shuffle"):
        study.budget({"trainable_decisions": 79505})


def test_published_protocol_digest():
    path = study.SUITE / "suite-contact-01.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == study.PLAN_SHA256
    assert study.PLAN_SHA256 in (study.SUITE / "suite-contact-01.md").read_text()
