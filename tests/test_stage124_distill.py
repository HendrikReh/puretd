"""The contact expert sees next-roller probabilities and ranks the mover's plays."""

import json

import numpy as np
import pytest
import torch

from model import ProbNetwork
from tools import stage124_distill as d


def row():
    def board(i):
        b = [0] * 26
        b[i], b[10] = 15, -15
        return b

    return {
        "game": 3300,
        "slot": 12,
        "board": board(20),
        "candidates": [board(19), board(18), board(17)],
        "parent": 1,
        "prob5": 1,
        "eq": [0.1, 0.06, -0.5],
        "teacher": [[p, 0.1, 0.01, 0.1, 0.01] for p in (0.45, 0.47, 0.75)],
    }


def test_training_rejects_test_games_and_validation_roots(tmp_path):
    path = tmp_path / "train"
    for game in [0, 2899, 2900, 3299, 3300, 5299, 5300]:
        path.write_text(json.dumps(dict(row(), game=game)))

        def load():
            return list(
                d.fit.rows(
                    path, d.fit.digest(path), "train", d.SLOTS, set(), games=d.GAMES["train"]
                )
            )

        if 3300 <= game < 5300:
            assert len(load()) == 1
        else:
            with pytest.raises(ValueError):
                load()


def test_expert_perspective_nesting_and_bounded_rollout_correction():
    r = row()
    teacher, eq, weight = d.targets(r)
    assert weight == 2
    assert teacher[0, 0] == 0.45
    _, changed, _ = d.targets(dict(r, rollout=[[0.4, 0.01], [0.03, 0.01], [-0.5, 0.01]]))
    np.testing.assert_allclose(changed - eq, [0.005, -0.005, 0.0], atol=1e-8)
    for wrong in [
        dict(r, eq=[-0.1, -0.06, 0.5]),
        dict(r, rollout=[[0, 0.01]]),
        dict(r, teacher=[[0.45, 0, 0.1, 0, 0.1]] * 3),
    ]:
        with pytest.raises(ValueError):
            d.targets(wrong)


def test_grouped_loss_negates_next_roller_and_masks_padding():
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    raw = mx.array([[[0.0, -2.0, -4.0, -2.0, -4.0]] * 4])
    prior = mx.sigmoid(raw)

    def loss(x):
        return d.objective(
            mx,
            nn,
            x,
            prior,
            prior,
            mx.array([[0.08, 0.0, -0.08, 3.0]]),
            mx.array([[True, True, True, False]]),
            mx.ones((1,)),
        )

    grad = np.array(mx.grad(loss)(raw))
    assert grad[0, 0, 0] > 0 > grad[0, 2, 0]
    np.testing.assert_array_equal(grad[0, 3], 0)


def test_gpu_updates_only_tail_and_exports_exactly(tmp_path):
    pytest.importorskip("mlx.core")
    torch.manual_seed(124)
    parent = ProbNetwork([12, 10, 8, 7, 6])
    saved = {k: v.clone() for k, v in parent.state_dict().items()}
    training = d.training_bank(parent, [row(), row()])
    validation = d.fit.cache(parent, [row()])
    candidate, stats = next(d.train(parent, training, validation, 333, epochs=1))
    assert np.isfinite(stats["loss"])
    for name, value in parent.state_dict().items():
        assert torch.equal(value, saved[name])
        if name.startswith(("trunk.0.", "trunk.2.", "trunk.4.")):
            assert torch.equal(value, candidate.state_dict()[name])
    assert not torch.equal(parent.head.bias, candidate.head.bias)
    pt = str(tmp_path / "fit.pt")
    candidate.save(pt)
    restored = ProbNetwork.load(pt)
    for k, v in candidate.state_dict().items():
        assert torch.equal(v, restored.state_dict()[k])
