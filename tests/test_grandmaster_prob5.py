import numpy as np
import pytest
import torch

from model import ProbNetwork
from tools import grandmaster_prob5 as gm


def data(rows, origin):
    x = np.zeros((rows, 196), dtype=np.float32)
    y = np.zeros((rows, 5), dtype=np.float32)
    x[:, 0] = np.arange(rows)
    x[:, 1] = origin
    y[:, 0] = x[:, 0] / 1000
    return x, y


def test_matched_rows_are_paired_without_replacement():
    td = data(120, 0)
    xb, yb = data(40, 1)
    tags = np.repeat([0, 2, 4], [20, 10, 10])
    bank = xb, yb, tags
    control = gm.mix(td, None, 100, 11)
    mixed = gm.mix(td, bank, 100, 11)
    assert np.array_equal(control[0][:80], mixed[0][:80])
    assert np.array_equal(control[1][:80], mixed[1][:80])
    assert np.array_equal(gm.mix(td, bank, 100, 11)[0], mixed[0])
    x, y = mixed
    assert np.array_equal(x[:, 0] / 1000, y[:, 0])
    assert x[:, 1].sum() == 20
    expert = x[80:, 0].astype(int)
    assert len(set(expert)) == 20
    assert sum(tags[expert] == 0) == 15
    assert sum(tags[expert] != 0) == 5


def test_bad_teacher_fails_closed():
    td = data(100, 0)
    x, y = data(40, 1)
    with pytest.raises(ValueError, match="tags"):
        gm.mix(td, (x, y, np.full(40, 5)), 100, 11)
    with pytest.raises(ValueError, match="too few"):
        gm.mix(td, None, 120, 11)
    with pytest.raises(ValueError, match="multiple"):
        gm.mix(td, None, 97, 11)
    with pytest.raises(ValueError):
        gm.mix(td, (x, y, np.zeros(40)), 100, 11)
    y[0, 1] = np.nan
    with pytest.raises(ValueError, match="probabilities"):
        gm.mix(td, (x, y, np.zeros(40)), 100, 11)


@pytest.mark.parametrize("raw", [True, False])
def test_depth_identity_preserves_equity(raw):
    net = ProbNetwork(hidden_sizes=[64, 32], raw_logits=raw)
    deeper = ProbNetwork.depth_expand(net, eps=0.0)
    assert gm.drift_meq(net, deeper, data(32, 0)[0]) < 0.001


def test_resume_rejects_seed_change_before_collecting(tmp_path):
    p = tmp_path / "source.pt"
    ProbNetwork(hidden_sizes=[64, 32]).save(p)
    torch.save({"config": {"seed": 42}}, tmp_path / "progress.pt")
    args = gm.parse_args(
        ["control", str(tmp_path), "--model", str(p), "--seed", "99", "--resume"]
    )
    with pytest.raises(ValueError, match="resume settings"):
        gm.run(args)


def test_refuse_existing_output(tmp_path):
    p = tmp_path / "source.pt"
    ProbNetwork(hidden_sizes=[64, 32]).save(p)
    args = gm.parse_args(["control", str(tmp_path), "--model", str(p)])
    with pytest.raises(FileExistsError):
        gm.run(args)


@pytest.mark.slow
def test_control_resume_matches_uninterrupted_weights(tmp_path, monkeypatch):
    pytest.importorskip("mlx.core")
    if not (gm.ROOT / "c_api/libpuretd_neon.so").is_file():
        pytest.skip("needs the Apple Silicon C collector")
    settings = ["--workers", "2", "--rounds", "2", "--games", "4", "--rows", "100"]
    direct, resumed = tmp_path / "direct", tmp_path / "resumed"
    gm.run(gm.parse_args(["control", str(direct), *settings]))
    save = gm._atomic_torch_save

    def interrupt(path, payload):
        save(path, payload)
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(gm, "_atomic_torch_save", interrupt)
        with pytest.raises(InterruptedError):
            gm.run(gm.parse_args(["control", str(resumed), *settings]))
    gm.run(gm.parse_args(["control", str(resumed), *settings, "--resume"]))
    assert (direct / "candidate.bin").read_bytes() == (
        resumed / "candidate.bin"
    ).read_bytes()
