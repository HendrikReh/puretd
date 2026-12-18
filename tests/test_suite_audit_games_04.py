"""Synthetic game pairs. No models or real logs are needed."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    import suite_audit_games_04 as audit
    import suite_eval_stats as stats
finally:
    sys.path.pop(0)


def test_swapped_legs_and_luck_coverage():
    n = 5000
    archive = {
        "pair_id": np.arange(n),
        "raw": np.tile([[1, -1], [2, -1], [-1, 1], [1, -2]], (n // 4, 1)),
        "luck": np.tile(
            [[0.5, -0.5], [1, -0.1], [-0.4, 0.2], [0.2, -0.9]], (n // 4, 1)
        ),
        "turns": np.full((n, 2), 5),
        "corrected": np.full((n, 2), 4),
        "cube_value": np.ones((n, 2)),
        "ended_by_drop": np.zeros((n, 2), bool),
    }
    scores, adjusted = stats.pair_scores(archive, n)
    scores["pairs"] = n
    paired = audit.reconstruct(archive, scores)
    np.testing.assert_allclose(paired["adjusted"], adjusted, atol=1e-14)
    assert paired["raw"][:4] == [0, 0.5, 0, -0.5]
    archive["luck"][1, 0] += 1
    with pytest.raises(AssertionError):
        audit.reconstruct(archive, scores)
    archive["pair_id"][0] = 1
    with pytest.raises(ValueError, match="reordered"):
        audit.reconstruct(archive, scores)


def test_paired_contrast_preserves_common_dice():
    a = [0.2, -0.4, 0.6, -0.1]
    b = [0.1, -0.5, 0.4, -0.2]
    actual = stats.strength(np.array(a) - np.array(b))
    audit.check_estimate([x - y for x, y in zip(a, b, strict=True)], actual)
    with pytest.raises(AssertionError):
        audit.check_estimate(
            [x - y for x, y in zip(a, reversed(b), strict=True)], actual
        )
