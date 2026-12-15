"""Keep the Stage 12.2 ranking experiment separate from validation and test games."""

import json

import numpy as np
import pytest
import torch

from model import ProbNetwork
from tools import stage122_contact as fit


def board(a, b):
    x = [0] * 26
    x[a], x[b] = 3, -4
    return x


def row(game=1100):
    return {
        "board": board(11, 8),
        "game": game,
        "slot": 8,
        "candidates": [board(10, 8), board(9, 8)],
        "eq": [0.11, 0.16],
        "parent": 0,
        "prob5": 0,
    }


def test_afterstate_is_encoded_for_the_next_roller():
    b = board(11, 8)
    b[0], b[25] = 2, 1
    x = fit.encode(b)
    assert x.shape == (196,)
    np.testing.assert_array_equal(x[4 * 16 : 4 * 17], [1, 1, 1, 0.5])
    np.testing.assert_array_equal(x[98 + 4 * 13 : 98 + 4 * 14], [1, 1, 1, 0])
    np.testing.assert_allclose(x[[96, 97, 194, 195]], [1, 9 / 15, 0.5, 11 / 15])


def test_test_games_and_wrong_contact_slots_fail_closed(tmp_path):
    p = tmp_path / "train.jsonl"
    for r in [
        row(3),
        row(850),
        dict(row(), slot=22),
        dict(row(), prob5=1),
        dict(row(), eq=[0.1, float("nan")]),
        dict(row(), candidates=[board(9, 8)] * 2),
    ]:
        p.write_text(json.dumps(r))
        with pytest.raises(ValueError):
            list(fit.rows(p, fit.digest(p), "train", [8], set()))
    with pytest.raises(ValueError, match="Invalid development bank"):
        list(fit.rows(p, "changed", "train", [8], set()))


def test_reversed_validation_successor_blocks_training(tmp_path):
    p = tmp_path / "rows"
    p.write_text(json.dumps(row(910)))
    blocked = set()
    assert len(list(fit.rows(p, fit.digest(p), "valid", [8], blocked))) == 1
    b = row()["candidates"][0]
    reversed_board = [b[25], *(-v for v in b[24:0:-1]), b[0]]
    r = dict(row(), board=board(13, 9), candidates=[board(12, 9), reversed_board])
    p.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="overlapping train"):
        list(fit.rows(p, fit.digest(p), "train", [8], blocked))


def test_cached_trunk_matches_full_network_and_prioritizes_errors():
    torch.manual_seed(7)
    model = ProbNetwork([12, 10, 8, 7, 6])
    bank = fit.cache(model, [row(), dict(row(), parent=1)])
    with torch.no_grad():
        x = torch.tensor(np.stack([fit.encode(b) for b in row()["candidates"]]))
        torch.testing.assert_close(bank.probs[:2], model(x))
    indices, gaps, weights = fit.pairs(bank)
    assert indices.tolist() == [[1, 0], [3, 2]]
    assert weights.tolist() == [3.0, 1.0]
    torch.testing.assert_close(gaps, torch.tensor([0.05, 0.05]))
    assert fit.choose(bank, np.zeros(4)).tolist() == [0, 2]
    assert fit.metrics(bank, bank.parent)["pr"] == pytest.approx(12.5)


def test_positive_mover_gap_reduces_the_opponents_equity():
    raw = torch.tensor([[[0.0, -2.0, -3.0, -2.0, -3.0]] * 2], requires_grad=True)
    loss = fit.objective(raw, raw.detach().sigmoid(), torch.tensor([0.02]), torch.ones(1))
    loss.backward()
    assert raw.grad[0, 0, 0] > 0
    assert raw.grad[0, 1, 0] < 0
    assert raw.grad.isfinite().all()


def test_training_does_not_change_parent_or_frozen_layers(monkeypatch):
    torch.manual_seed(10)
    parent = ProbNetwork([12, 10, 8, 7, 6])
    prior = {k: v.clone() for k, v in parent.state_dict().items()}
    training = fit.cache(parent, [row()])
    validation = fit.cache(parent, [dict(row(), candidates=[board(7, 4), board(6, 4)])])
    monkeypatch.setattr(fit, "ARMS", (("tail", 0.0001, 2),))
    candidate, selected, curve = fit.train(parent, training, validation)
    assert selected in curve and len(curve) == 2
    for name, value in parent.state_dict().items():
        assert torch.equal(value, prior[name])
        if name.startswith(("trunk.0.", "trunk.2.", "trunk.4.")):
            assert torch.equal(value, candidate.state_dict()[name])
    assert not torch.equal(parent.head.bias, candidate.head.bias)
