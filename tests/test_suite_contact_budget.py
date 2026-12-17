"""Reproduce the Contact 03 proposal without any private game or model files."""

import hashlib
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    import suite_contact as study
    import suite_contact_budget as budget
finally:
    sys.path.pop(0)


def read(name):
    return json.loads((study.SUITE / name).read_bytes())


def test_game_counts_include_zeros_and_correlation():
    # Clustering successes together gives more uncertainty at the same rate.
    a = budget.Totals.collect([2, 2, 0], [0, 2, 0])
    b = budget.Totals.collect([2, 2, 0], [1, 1, 0])
    assert a.rate == b.rate == 0.5
    assert a.variance == pytest.approx((3 / 2) * (1 + 1) / 16)
    assert b.variance == 0
    assert b.needed(10) == 20
    with pytest.raises(ValueError, match="finite budget"):
        a.needed(10)
    with pytest.raises(ValueError, match="per-game"):
        budget.Totals.collect([0, 2], [1, 1])


def test_published_sample_sizes_are_minimal_for_the_planning_bounds():
    saved = read("suite-contact-sizing-03.json")
    totals = saved["game_totals"]
    answer = budget.estimate(totals)
    assert answer == saved["estimates"]
    for n, result in answer["prefixes"].items():
        rate = budget.Totals(**totals["confirmed"][n])
        count = result["with_margin"]
        assert rate.bounds(count - 1)[0] < 1024 <= rate.bounds(count)[0]
        assert result["mean_only"] == math.ceil(1024 / rate.rate)
    target = answer["budgets"]["rounded_target"]
    assert target["choices"] == 5760 <= answer["supply_prediction"][0]
    assert target["prediction"][0] >= 1024
    totals["confirmed"]["64"]["y"] += 1
    with pytest.raises(ValueError, match="disagree"):
        budget.estimate(totals)


def test_frozen_recipe_changes_only_review_coverage_and_streams():
    proposal = read("suite-contact-03.json")
    old = study.load(
        study.SUITE / "suite-contact-02.json", proposal["previous_protocol_sha256"]
    )
    for path, digest in proposal["evidence"].items():
        study.checked(study.SUITE / path, digest)
    for name in ("pinned_inputs", "limits", "previous_freeze_sha256"):
        assert proposal[name] == old[name]
    review = proposal["review"]
    for name, value in old["review"].items():
        if name not in ("maximum_changes", "max_trial_plays"):
            assert review[name] == value
    size = proposal["partition"]["train"]["decisions"]
    weight = size * review["confirmed_ranking_share"]
    required = review["min_confirmed"]
    assert required == budget.MINIMUM == 1024
    assert (
        weight / required <= review["individual_weight_limit"] < weight / (required - 1)
    )
    assert (size - weight) / (size - review["maximum_changes"]) <= 1
    pairs = review["paired_trials"] * review["maximum_changes"]
    assert review["maximum_changes"] == budget.CAP
    assert (
        review["planning_target"]
        == read("suite-contact-sizing-03.json")["estimates"]["budgets"][
            "rounded_target"
        ]["choices"]
    )
    assert pairs == review["max_paired_trials"] == 393216
    assert 2 * pairs == review["max_trial_plays"] == 786432
    fit = proposal["fit"]
    assert proposal["partition"] == {**old["partition"], "seed_base": 13300000000}
    assert fit == {
        **old["fit"],
        "order_seed": 1336709,
        "shuffle_sha256": fit["shuffle_sha256"],
    }
    orders = study.orders(fit["order_seed"], size)
    assert (
        hashlib.sha256(b"".join(order.tobytes() for order in orders)).hexdigest()
        == fit["shuffle_sha256"]
    )
    assert (
        fit["epochs"] * size
        == fit["visits_per_arm"]
        == fit["batch"] * fit["updates_per_arm"]
    )
    previous = old["paired_games"]
    assert proposal["paired_games"] == {
        **previous,
        "development": {**previous["development"], "seed": 13387903},
        "tier1": {**previous["tier1"], "seed": 13387904},
    }
    assert proposal["checker"] == {**old["checker"], "bootstrap_seed": 1339101}


def test_exclusions_include_every_contact_02_raw_identity_and_roll():
    proposal = read("suite-contact-03.json")
    split = read("suite-contact-splits-02.json")
    records = proposal["additional_exclusions"]
    assert records[split["run"] + "/queries.bin"] == {
        "records": split["results"]["queries"],
        "bytes_per_record": 26,
        "sha256": split["results"]["queries_sha256"],
    }
    result = budget.SOURCE
    assert records[result["review"]["run"] + "/roots.bin"] == {
        "records": result["audit"]["roll_records"],
        "bytes_per_record": 28,
        "sha256": result["review"]["results"]["files"]["roots.bin"],
    }
