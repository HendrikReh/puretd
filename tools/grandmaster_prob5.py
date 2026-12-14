"""Matched Prob5 control, online expert and depth experiments on Apple Silicon.

Each round uses the same fixed number of updates in every arm. The expert
replaces 20% of the training rows with NEW Rust labels from the pre-update
network. Validation references never enter the training process.
"""

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    os.environ["VECLIB_MAXIMUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from model import ProbNetwork, prob5_postprocess, prob5_to_equity
from puretd.training.mlx_trainer import MlxProb5Trainer
from puretd.training.threaded_collect import ThreadedCollector
from tools.export_bgnv_stdlib import export_pt_to_bgnv
from trainer import (
    DEFAULT_MAX_EPISODE_PLIES,
    _atomic_torch_save,
    snapshot_model_payload,
)

DEFAULT = ROOT / "best_models/experimental/cubeless_prob5_768_768_512_256_256.pt"
LABELER = ROOT / "rust/target/release/examples/label_bank"


def check_rows(x, y):
    if (
        x.shape != (len(y), 196)
        or y.shape != (len(x), 5)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or np.any(y < 0)
        or np.any(y > 1)
    ):
        raise ValueError("invalid perspective196 features or Prob5 probabilities")


def mix(td, bank, rows, seed):
    """Sample without replacement. Tags 2 and 4 are hard roots and rivals."""
    if rows <= 0 or rows % 20:
        raise ValueError("need a positive multiple of 20 rows")
    x, y = td
    check_rows(x, y)
    if len(x) < rows:
        raise ValueError("too few TD rows for a matched control, increase --games")
    ids = np.random.default_rng(seed).permutation(len(x))[:rows]
    if bank is None:
        return x[ids], y[ids]
    xb, yb, tags = bank
    check_rows(xb, yb)
    if tags.shape != (len(xb),) or not np.isin(tags, [0, 2, 4]).all():
        raise ValueError("unexpected label_bank tags")
    rng = np.random.default_rng(seed + 1)
    unit = rows // 20
    broad = rng.choice(np.flatnonzero(tags == 0), 3 * unit, replace=False)
    hard = rng.choice(np.flatnonzero(tags != 0), unit, replace=False)
    keep = ids[: 16 * unit]
    expert = np.concatenate((broad, hard))
    return np.concatenate((x[keep], xb[expert])), np.concatenate((y[keep], yb[expert]))


def labels(model, directory, rows, seed, workers):
    # A hard root can yield fewer than two rivals. If necessary, regenerate
    # with enough roots for the requested quota even without rivals.
    needed = rows // 20
    for roots in dict.fromkeys([math.ceil(needed * 0.4), needed]):
        path = directory / f"bank-{roots}.npz"
        subprocess.run(
            [
                str(LABELER),
                "--mode",
                "prob5",
                "--model",
                str(model),
                "--bearoff",
                str(ROOT / "local-exports/bg_bearoff_c.bin"),
                "--out",
                str(path),
                "--broad-positions",
                str(3 * needed),
                "--hard-positions",
                str(roots),
                "--hard-weight",
                "1",
                "--rollout-trials",
                "72",
                "--rollout-truncate",
                "12",
                "--rollout-vr-plies",
                "6",
                "--threads",
                str(workers),
                "--seed",
                str(seed),
            ],
            check=True,
        )
        with np.load(path, allow_pickle=False) as data:
            if np.count_nonzero(np.isin(data["tag"], [2, 4])) >= needed:
                return data["x"], data["tgt"], data["tag"]
    raise RuntimeError("insufficient hard labels")


@torch.no_grad()
def drift_meq(parent, child, x):
    def equity(net):
        p = net(torch.from_numpy(x))
        return prob5_to_equity(prob5_postprocess(p.sigmoid() if net.raw_logits else p))

    return (equity(parent) - equity(child)).abs().mean().item() * 1000


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=("control", "expert", "depth"))
    p.add_argument("out", type=Path)
    p.add_argument("--model", type=Path, default=DEFAULT)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--games", type=int, default=100, help="games per round")
    p.add_argument("--rows", type=int, default=4000, help="rows per round in all arms")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--seed", type=int, default=20261214)
    p.add_argument("--lr", type=float, default=4e-6)
    p.add_argument("--eps", type=float, default=1e-5, help="depth expansion noise")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)
    if min(args.rounds, args.games, args.rows, args.workers) < 1 or args.rows % 20:
        p.error("positive counts required, rows must be divisible by 20")
    if not (
        0 < args.lr < math.inf and 0 <= args.eps < math.inf and 0 <= args.seed < 2**32
    ):
        p.error("invalid learning rate, depth noise or seed")
    return args


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    config = {
        k: v for k, v in vars(args).items() if k not in ("out", "resume", "model")
    }
    config["parent_sha256"] = hashlib.sha256(args.model.read_bytes()).hexdigest()
    config["version"] = 1
    if args.arm == "expert":
        config["labeler_sha256"] = hashlib.sha256(LABELER.read_bytes()).hexdigest()
    out = args.out
    checkpoint = out / "progress.pt"
    parent = ProbNetwork.load(args.model)
    if parent.encoder_name != "perspective196" or parent.activation != "relu":
        raise ValueError("expected a perspective196 ReLU Prob5 checkpoint")
    if args.resume:
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if state["config"] != config:
            raise ValueError("resume settings differ from saved experiment")
        history = state["history"]
        net = ProbNetwork.load(checkpoint)
    else:
        out.mkdir(parents=True, exist_ok=False)
        history = []
        net = (
            ProbNetwork.depth_expand(parent, eps=args.eps)
            if args.arm == "depth"
            else parent
        )
    trainer = MlxProb5Trainer(
        net, lr=args.lr, pw_weight=1.0, use_mse=False, grad_clip=1.0
    )
    if args.resume and not trainer.load_optimizer_state(state["optimizer"]):
        raise ValueError("could not restore MLX optimizer")
    pool = ThreadedCollector(args.workers, "neon")
    try:
        for i in range(len(history), args.rounds):
            start = time.monotonic()
            seed = args.seed + 10 * i
            handle = pool.submit_round(
                trainer.export_weights_memory(),
                args.games,
                random.Random(seed),
                oneply=True,
                jacoby=False,
                max_plies=DEFAULT_MAX_EPISODE_PLIES,
                use_arena=True,
                shared_counter=False,
                chunk_eps=4,
            )
            x, y, discarded, _ = handle.get_assembled()
            if discarded or x is None:
                raise RuntimeError(
                    f"incomplete collection in round {i}: {discarded} discarded"
                )
            record = {
                "round": i + 1,
                "games": args.games,
                "collected": len(x),
                "td": args.rows,
                "broad": 0,
                "hard": 0,
                "seed": seed,
            }
            if args.arm == "depth" and i == 0:
                drift = drift_meq(parent, net, x)
                if not drift <= 1:
                    raise ValueError(f"excessive initial displacement {drift:.4f} mEq")
                record["initial_mae_meq"] = drift
            bank = None
            if args.arm == "expert":
                with tempfile.TemporaryDirectory(dir=out) as tmp:
                    teacher = Path(tmp) / "teacher.bin"
                    export_pt_to_bgnv(args.model if i == 0 else checkpoint, teacher)
                    record["teacher_sha256"] = hashlib.sha256(
                        teacher.read_bytes()
                    ).hexdigest()
                    bank = labels(teacher, Path(tmp), args.rows, seed + 1, args.workers)
                record.update(
                    td=args.rows * 4 // 5,
                    broad=args.rows * 3 // 20,
                    hard=args.rows // 20,
                )
            tx, ty = mix((x, y), bank, args.rows, seed + 2)
            perm = (
                np.random.default_rng(seed + 4).permutation(args.rows).astype(np.int32)
            )
            loss, _ = trainer.train_round(tx, ty, perm, 256, return_batch_losses=False)
            trainer.sync_to_torch(net)
            if not math.isfinite(loss) or not all(
                torch.isfinite(p).all() for p in net.parameters()
            ):
                raise RuntimeError("nonfinite training update")
            record.update(bce=float(loss), seconds=time.monotonic() - start)
            history.append(record)
            payload = snapshot_model_payload(net)
            payload.update(
                config=config,
                history=history,
                optimizer=trainer.export_optimizer_state(),
            )
            _atomic_torch_save(str(checkpoint), payload)
            print(json.dumps(record), flush=True)
    finally:
        pool.close()
    _atomic_torch_save(str(out / "candidate.pt"), snapshot_model_payload(net, config))
    export_pt_to_bgnv(out / "candidate.pt", out / "candidate.bin")
    (out / "metrics.json").write_text(
        json.dumps({"config": config, "history": history}, indent=2) + "\n"
    )


if __name__ == "__main__":
    run(parse_args(sys.argv[1:]))
