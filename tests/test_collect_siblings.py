"""tools/collect_siblings.py: bank layout, sample weights, determinism,
and compatibility with tools/distill.py."""

import importlib.util
import os

import numpy as np
import pytest

from model import TDNetwork

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PATH = os.path.join(_ROOT, "tools", "collect_siblings.py")
_spec = importlib.util.spec_from_file_location("collect_siblings", _PATH)
cs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cs)


def _cubeful_net():
    return TDNetwork(
        hidden_sizes=[8], output_mode="equity", encoder_name="cubeful_perspective196"
    )


def _collect(tmp_path, name, model, seed=3, games=2):
    out = str(tmp_path / f"{name}.npz")
    cs.main(
        [
            "--models",
            model,
            "--games",
            str(games),
            "--workers",
            "1",
            "--seed",
            str(seed),
            "--out",
            out,
        ]
    )
    return out


@pytest.fixture
def model_path(tmp_path):
    path = str(tmp_path / "cubeful.pt")
    import torch

    # A random untrained actor can discard both games at the ply limit.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3)
        _cubeful_net().save(path)
    return path


def test_bank_layout_and_weights(tmp_path, model_path):
    out = _collect(tmp_path, "bank", model_path)
    with np.load(out) as d:
        assert {"enc", "w", "game_mode", "model", "meta"} <= set(d.files)
        assert str(d["game_mode"]) == "cubeful-money"
        enc, w = d["enc"], d["w"]
        offsets = d["game_offsets"]
        assert offsets.shape == (3,) and offsets[0] == 0 and offsets[-1] == len(enc)
        assert np.all(np.diff(offsets) >= 0)
        assert len(d["game_ids"]) == 2
    assert enc.dtype == np.float32 and enc.ndim == 2 and enc.shape[1] == 200
    assert len(enc) > 0 and w.shape == (len(enc),)
    assert np.isfinite(w).all() and (w > 0).all() and w.max() <= 3.0
    # Exactly one cube-perspective bit per row; is_cube_action is 0 or 1.
    np.testing.assert_array_equal(enc[:, 196:199].sum(axis=1), 1.0)
    assert set(np.unique(enc[:, 199])) <= {0.0, 1.0}


def test_same_seed_is_deterministic(tmp_path, model_path):
    a = _collect(tmp_path, "a", model_path)
    b = _collect(tmp_path, "b", model_path)
    with np.load(a) as da, np.load(b) as db:
        np.testing.assert_array_equal(da["enc"], db["enc"])
        np.testing.assert_array_equal(da["w"], db["w"])


def test_rejects_non_cubeful_model(tmp_path):
    path = str(tmp_path / "cubeless.pt")
    TDNetwork(hidden_sizes=[8], output_mode="equity").save(path)
    with pytest.raises(SystemExit):
        _collect(tmp_path, "bad", path)


def test_bank_loads_in_distill_with_weights(tmp_path, model_path):
    from tools.distill import load_rows_np

    out = _collect(tmp_path, "bank", model_path)
    x, y, w, _ = load_rows_np([out], _cubeful_net(), use_weights=True)
    assert x.shape[1] == 200 and y is None
    assert w is not None and w.shape == (len(x),)
