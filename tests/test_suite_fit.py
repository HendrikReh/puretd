"""Synthetic label handoff, paired fitting and native scoring boundaries."""

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    import suite_contact as study
    import suite_fit as driver
    import suite_fit_data as data
    import suite_fit_train as train
    import suite_labels as labels
    import suite_queue as queue
finally:
    sys.path.pop(0)


@pytest.mark.parametrize("reply, busy", [({"busy": False}, False), ({"busy": True}, True), ({}, True)])
def test_dashboard_health_probe(monkeypatch, reply, busy):
    import io

    class Dashboard:
        def request(self, method, path):
            assert (method, path) == ("GET", "/api/health")

        def getresponse(self):
            response = io.StringIO(json.dumps(reply))
            response.status = 200
            return response

        def close(self):
            pass

    monkeypatch.setattr(driver.http.client, "HTTPConnection", lambda *a, **k: Dashboard())
    monkeypatch.setattr(driver.subprocess, "check_output", lambda *a, **k: "")
    assert driver.other_work() is busy


def test_paired_schedule_and_frozen_permutations():
    b, t = study.FIT["arms"]
    a, c, d = sorted(map(int, study.FIT["shuffle_sha256"]))
    assert list(train.schedule()) == [(b, a), (t, a), (t, c), (b, c), (b, d), (t, d)]
    for seed in (a, c, d):
        order = train.shuffles(seed, 79503)
        assert len(order) == 4 and all(len(o) % 256 == 143 for o in order)
    with pytest.raises(ValueError, match="order"):
        train.shuffles(a, 4)


def test_selection_tiebreaks():
    a = {"pr": 0.1, "probability_rmse": 0.2, "seed": 10, "epoch": 1}
    for key, value in a.items():
        assert train.rank(a) < train.rank({**a, key: value + 1})


def test_exact_finish_in_pr_only_and_incomplete_grades():
    valid = [
        {"eq": [0, 0.02], "parent": 0, "exact": False},
        {"eq": [2, 3], "parent": 1, "exact": True},
    ]
    blob = struct.pack("<10fII", *([0.25] * 10), 0, 1)
    picks, raw = train.decode(blob, valid)
    result = train.metrics(valid, picks, raw, np.zeros(10))
    assert result == {
        "pr": 5.0,
        "probability_rmse": 0.25,
        "changed": 0,
        "decisions": 2,
        "plays": 4,
    }
    for bad in [
        blob[:-1],
        blob + b"x",
        blob[:-4] + struct.pack("<I", 2),
        struct.pack("<f", float("nan")) + blob[4:],
    ]:
        with pytest.raises(ValueError):
            train.decode(bad, valid)
    with pytest.raises(ValueError, match="Terminal"):
        train.metrics(valid, [0, 0], raw, raw)


def test_queue_blocks_missing_mismatched_and_repeated_runs(tmp_path):
    record = {
        "run_id": labels.RUN,
        "plan": str(tmp_path / "plan.json"),
        "plan_sha256": "a",
        "finished_utc": None,
    }
    state = {"active": record, "history": []}
    assert driver.label_state(state, tmp_path, "a") == "waiting-for-labels"
    with pytest.raises(ValueError):
        driver.label_state(state, tmp_path, "b")
    record.update(finished_utc="now", decision="stop")
    state = {"active": None, "history": [record]}
    with pytest.raises(ValueError, match="blocked"):
        driver.label_state(state, tmp_path, "a")
    record["decision"] = "continue"
    assert driver.label_state(state, tmp_path, "a") == "ready"
    state["active"] = {"run_id": "third-party"}
    assert driver.label_state(state, tmp_path, "a") == "waiting-for-mac"
    state["active"] = {"run_id": driver.RUN}
    with pytest.raises(ValueError, match="already"):
        driver.label_state(state, tmp_path, "a")


def board(i):
    b = [0] * 26
    b[i], b[10] = 15, -15
    return b


class Synthetic:
    def __init__(self, *args):
        pass

    def remaining(self):
        return 10

    @staticmethod
    def check_probs(values, reference):
        assert abs(1 - 2 * values[0] - reference) < 1e-6
        return values

    def grade(self, lines):
        result = []
        for line in lines:
            r = json.loads(line)
            if r["candidates"][0][23] == -15:
                grades = [None, None]
                pick = 1
            else:
                grades = [[0.5, 0, 0, 0, 0, 0], [0.495, 0, 0, 0, 0, -0.01]]
                pick = 0
            result.append(
                data.engines.label(
                    r,
                    {"slot": r["slot"], "picks": [pick]},
                    [r["game"], r["turn"], grades],
                    self.check_probs,
                )
            )
        return result

    def review(self, requests):
        return [[[s, 0.02, 0] for s in r["seeds"]] for r in requests]


@pytest.fixture
def complete(tmp_path, monkeypatch):
    folder = tmp_path / "labels"
    folder.mkdir()
    monkeypatch.setattr(queue, "DATABASE", tmp_path / "queue.sqlite")
    monkeypatch.setattr(labels, "inputs", lambda _: {})
    monkeypatch.setattr(labels, "Engines", Synthetic)
    monkeypatch.setattr(data.engines, "Engines", Synthetic)
    monkeypatch.setattr(labels, "SHARD_ROWS", 2)
    limits = {
        "trainable_decisions": 4,
        "validation_nonterminal": 1,
        "teacher_nonterminal": 10,
        "exact_plays": 4,
        "train_shortlist_plays": 8,
    }
    for key, value in limits.items():
        monkeypatch.setitem(labels.LIMITS, key, value)
    for split, slots in (("train", [8, 13, 1, 7, 3]), ("valid", [8, 8])):
        n = len(slots)
        monkeypatch.setitem(
            study.SPLIT["partitions"],
            split,
            {"retained": n, "legal_alternatives": 2 * n},
        )
        exact = [[0] + [0] * 22 + [-15, 0, 0], [1] + [0] * 22 + [-14, 0, 0]]
        labels.write_rows(
            tmp_path / (split + ".jsonl"),
            (
                {
                    "game": 3712 if split == "train" else 3100,
                    "turn": i,
                    "slot": slot,
                    "candidates": sorted([board(17), board(19)])
                    if i < n - 1
                    else exact,
                }
                for i, slot in enumerate(slots)
            ),
        )
    plan = {
        "owner": "unit",
        "run_id": labels.RUN,
        "paths": {"bank": str(tmp_path)},
        "inputs": {},
        "python": labels.platform.python_version(),
    }
    labels.write_json(folder / "plan.json", plan)
    entry = queue.update(
        argparse.Namespace(
            command="reserve",
            run_id=labels.RUN,
            owner="unit",
            plan=folder / "plan.json",
        )
    )
    labels.run(folder)
    return folder, entry["plan_sha256"]


def test_reconstruct_and_detect_bank_tampering(complete):
    folder, digest = complete
    evidence = data.verify(folder, digest)
    assert evidence["weight_sums"] == {"broad": 4, "targeted": 4}
    assert evidence["slots"]["8"]["confirmed"] == 1
    with (folder / "shards/train-0000.jsonl").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="Digest"):
        data.verify(folder, digest)


def test_bad_receipt_blocks_start(complete):
    folder, digest = complete
    (folder / "report.json").write_text("{}")
    with pytest.raises(ValueError, match="Digest"):
        data.verify(folder, digest)


def test_fit_failure_releases_only_fit(complete, tmp_path, monkeypatch):
    folder, digest = complete
    out = tmp_path / "fit"
    out.mkdir()
    monkeypatch.setattr(driver, "environment", lambda _: {})
    monkeypatch.setattr(driver, "other_work", lambda: False)

    def fail(*args):
        assert queue.status()["active"]["run_id"] == driver.RUN
        raise RuntimeError("interrupted")

    monkeypatch.setattr(train, "fit_both", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        driver.fit(out, folder, "unit", tmp_path, digest, lambda *a, **k: None)
    assert queue.status()["active"] is None
    assert [r["decision"] for r in queue.status()["history"]] == ["stop", "continue"]
    assert not (out / "fit.json").exists()


def test_matched_mlx_fits_reload_exports_and_release(complete, tmp_path, monkeypatch):
    pytest.importorskip("mlx.core")
    folder, digest = complete
    out = tmp_path / "fit"
    out.mkdir()
    monkeypatch.setattr(driver, "environment", lambda _: {})
    monkeypatch.setattr(driver, "other_work", lambda: False)
    model = train.fit.ProbNetwork([12, 10, 8, 7, 6])
    pt = tmp_path / "parent.pt"
    binary = tmp_path / "parent.bin"
    model.save(str(pt))
    train.fit.export_live(model, str(binary))
    monkeypatch.setitem(
        study.PLAN,
        "parent",
        {
            "checkpoint": str(pt),
            "sha256": study.digest(pt),
            "export_sha256": study.digest(binary),
        },
    )
    monkeypatch.setitem(study.FIT, "batch", 3)
    monkeypatch.setitem(study.FIT, "epochs", 2)
    shuffles = {
        str(s): hashlib.sha256(
            b"".join(v.tobytes() for v in study.orders(s, 4))
        ).hexdigest()
        for s in [1, 2]
    }
    monkeypatch.setitem(study.FIT, "shuffle_sha256", shuffles)
    for key, value in {
        "updates_per_arm": 8,
        "decision_visits_per_arm": 16,
        "validation_passes_per_arm": 4,
        "validation_plays_per_arm": 16,
    }.items():
        monkeypatch.setitem(labels.LIMITS, key, value)

    def score(self, binary, timeout):
        assert timeout > 0 and binary.is_file()
        self.reference = np.zeros(10)
        return train.metrics(self.records, [0, 1], self.reference, self.reference)

    monkeypatch.setattr(train.Validation, "score", score)
    driver.fit(out, folder, "unit", tmp_path, digest, lambda *a, **k: None)
    result = json.loads((out / "fit.json").read_text())
    assert len(result["curve"]) == 8
    for arm, chosen in result["selected"].items():
        assert (chosen["epoch"], chosen["seed"]) == (1, 1)
        selected = train.fit.ProbNetwork.load(str(out / arm / "selected.pt"))
        for k, v in model.state_dict().items():
            if k.startswith(("trunk.0.", "trunk.2.", "trunk.4.")):
                assert torch.equal(v, selected.state_dict()[k])
        assert not torch.equal(model.head.bias, selected.head.bias)
        study.checked(out / arm / "selected.bin", chosen["export_sha256"])
    assert queue.status()["active"] is None
    assert queue.status()["history"][0]["decision"] == "continue"
