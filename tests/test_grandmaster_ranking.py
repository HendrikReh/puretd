import json

import numpy as np
import pytest
import torch

from model import prob5_postprocess, prob5_to_equity
from tools import grandmaster_ranking as r


def test_prob5_gradient_with_nested_saturation():
    raw = torch.tensor(
        [
            [0.0, 2.0, 4.0, 3.0, 5.0],
            [-23.0, 50.0, 20.0, 10.0, 11.0],
            [3.0, -4.0, -5.0, -7.0, -8.0],
        ],
        requires_grad=True,
    )
    actual = r.equity(raw)
    torch.testing.assert_close(
        actual,
        prob5_to_equity(prob5_postprocess(raw.detach().sigmoid())),
        rtol=0,
        atol=0,
    )
    actual.sum().backward()
    assert torch.isfinite(raw.grad).all()


def test_rank_gradient_favors_smaller_opponent_value_and_ignores_close_pairs():
    y = torch.tensor([[0.3, -0.4], [-0.2, 0.1], [0.03, 0.02], [0.0, 0.0]])
    v = torch.zeros_like(y, requires_grad=True)
    loss = r.rank_loss(v, y)
    loss.backward()
    assert v.grad[0, 0] < 0 and v.grad[0, 1] > 0
    assert v.grad[1, 0] > 0 and v.grad[1, 1] < 0
    assert torch.count_nonzero(v.grad[2:]) == 0
    assert r.rank_loss(v[2:], y[2:]).item() == 0
    assert r.rank_loss(-v.grad, y) < loss
    assert r.rank_loss(v.flip(1), y.flip(1)).item() == pytest.approx(loss.item())


def test_rank_diagnostic_preserves_first_move_ties():
    p = torch.tensor([[0.0, 0.0], [0.2, 0.1], [0.2, 0.1], [0.1, 0.0]])
    y = torch.tensor([[0.2, 0.0], [0.2, 0.0], [0.0, 0.2], [0.0, 0.01]])
    result = r.metrics(p, y)
    assert result["clear"] == 3 and result["clear_errors"] == 2
    assert result["correct_reversals"] == result["wrong_reversals"] == 1
    assert result["mean_regret_meq"] == pytest.approx(102.5)


def test_paired_row_order():
    x = np.arange(6, dtype="f")[:, None]
    p, t = r.pairs((x, -x), np.array([[1, 4, 5], [0, 2, 3]]))
    assert p.squeeze(-1).tolist() == [[4, 5], [2, 3]]
    torch.testing.assert_close(p, -t)


def test_balance_only_weights_rollout_favored_alternatives():
    equal = torch.zeros((2, 2))
    directions = torch.tensor([[0.2, 0], [0, 0.2]])
    base = r.rank_loss(equal, directions)
    weighted = r.rank_loss(equal, directions, 7.0)
    assert weighted.item() == pytest.approx(4 * base.item())


def test_gain_resamples_the_same_pairs_and_keeps_close_gaps():
    target = torch.tensor([[0.5, 0], [0.25, 0], [0, 0.02]])
    control = torch.zeros_like(target)
    better = torch.tensor([[1.0, 0], [0, 1.0], [1.0, 0]])
    assert r.paired_gain(control, control, target)["ci95_meq"] == [0, 0]
    gain = r.paired_gain(control, better, target)
    assert gain["better"] == gain["worse"] == 1
    assert gain["gain_meq"] == pytest.approx(160)
    assert gain["ci95_meq"][0] < 0 < gain["ci95_meq"][1]


def test_validation_rejects_reused_features_and_incomplete_banks(tmp_path):
    p = tmp_path / "new.npz"
    meta = {
        "partial": False,
        "seed": 840200,
        "mode": "prob5",
        "pre_bearoff": "single-runner-170-200-v1",
        "rollout": {"trials": 324, "truncate_plies": 32, "vr_plies": 8},
    }
    x = np.zeros((240, 196), dtype=np.float32)
    x[:, :8] = np.unpackbits(np.arange(240, dtype=np.uint8)[:, None], axis=1)

    def save():
        np.savez(
            p,
            x=x,
            tgt=np.zeros((240, 5), dtype=np.float32),
            tag=np.repeat([2, 4], [80, 160]),
            meta=json.dumps(meta),
        )

    save()
    with pytest.raises(ValueError, match="overlap"):
        r.validation_data(p, {r.gc.feature_key(x[-1])})
    with pytest.raises(ValueError, match="bands"):
        r.validation_data(p, set())
    meta["partial"] = True
    save()
    with pytest.raises(ValueError, match="configuration"):
        r.validation_data(p, set())
