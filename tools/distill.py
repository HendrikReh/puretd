#!/usr/bin/env python3
"""Distil a student net from a teacher's 0-ply evaluations or precomputed ExIt targets.

Rows come from position banks written by `tools/collect_positions.py` (`enc` +
optional `tgt`) or native Rust ExIt banks written by `label_bank.rs` (`x`, `tgt`,
optional `w`, `tag`, `meta`).

Modes:
  - Default (0-ply teacher distillation): `--teacher` labels every row at 0-ply
    and the student is fit to the teacher's outputs.
  - ExIt / precomputed targets (`--use-bank-targets`): trains directly on `tgt`
    from the `.npz` bank(s), skipping the teacher forward pass. When `w` is
    present in the bank(s), sample-weighted MSE / BCE is used automatically
    (opt out with `--no-weights`).

Supports `--device mlx` (compiled MLX Metal GPU forward + weighted loss +
backward + Adam via `mx.compile`), `--lr-schedule {linear,cosine}`,
`--grad-clip`, and `--metrics-log PATH`.

The output is a normal checkpoint (`TDNetwork.save` / `ProbNetwork.save`)
that the trainers can `--resume`. Its `train_params` record provenance and
final validation scores. Never overwrites.

Usage:
  python tools/distill.py --teacher best_models/cubeless_prob5_512_512_256_256.pt \\
      --init-from best_models/cubeless_prob5_512_512_256_256.pt --hidden 512,512 \\
      --rows bank.npz --epochs 20 --lr 1e-3 --end-lr 1e-5 --out student.pt

  python tools/distill.py --resume working_models/cf_5l.pt --rows exit_bank.npz \\
      --use-bank-targets --lr-schedule cosine --device mlx --epochs 8 \\
      --lr 2e-4 --end-lr 1e-5 --out working_models/cf_5l_exit.pt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tools import training_audit as audit
from tools.metrics_log import (
    InterruptGuard, MetricsLogger, apply_torch_optimizer_state,
    build_network_from_meta, build_resume_payload, extract_torch_optimizer_state,
    load_resume_state, remove_resume_state, resume_sidecar_path,
    save_resume_state, validate_resume_model_meta,
)

LABEL_CHUNK = 65536


def _md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _npz_fingerprint(npz_file, path: str) -> str:
    """Fast content fingerprint for an already-open `.npz` archive.

    Hashes the ZIP central directory entries (filename, uncompressed size,
    compressed size, CRC-32) plus file size so 2 GB+ banks are not re-read
    from disk a second time just for provenance metadata. Falls back to
    full `_md5(path)` if the object has no `.zip` handle.
    """
    zf = getattr(npz_file, "zip", None)
    if zf is None:
        return _md5(path)
    h = hashlib.md5()
    try:
        h.update(f"size:{os.path.getsize(path)}\n".encode("utf-8"))
    except OSError:
        pass
    for info in sorted(zf.infolist(), key=lambda zi: zi.filename):
        h.update(
            f"{info.filename}:{info.file_size}:{info.compress_size}:{info.CRC}\n".encode("utf-8")
        )
    return h.hexdigest()


def parse_hidden(s: str):
    try:
        hidden = [int(x) for x in s.split(",")]
    except ValueError:
        raise SystemExit(f"--hidden {s!r}: expected e.g. 512 or 512,512")
    if not hidden or min(hidden) < 1:
        raise SystemExit(f"--hidden {s!r}: sizes must be positive")
    return hidden


def _describe(net) -> str:
    n = sum(p.numel() for p in net.parameters())
    return f"{type(net).__name__} hidden={net.hidden_sizes} {net.output_mode} {n:,} params"


def check_student(ref_net, student, what: str) -> None:
    """The student must read the reference net's rows and match its output spec."""
    for attr in ("input_size", "encoder_name", "output_mode"):
        if getattr(student, attr) != getattr(ref_net, attr):
            raise SystemExit(
                f"{what}: {attr}={getattr(student, attr)!r}, "
                f"expected {getattr(ref_net, attr)!r}"
            )


def build_student(ref_net, hidden, init_from):
    """Fresh student of `ref_net`'s kind; `init_from` copies the
    leading prefix of shape-matching hidden layers (head fresh)."""
    from model import ProbNetwork, TDNetwork, load_model
    if ref_net.output_mode == "prob5":
        stu = ProbNetwork(hidden_sizes=hidden, input_size=ref_net.input_size,
                          activation=ref_net.activation,
                          encoder_name=ref_net.encoder_name,
                          raw_logits=ref_net.raw_logits)
        key = lambda i: f"trunk.{2 * i}"
    else:
        stu = TDNetwork(hidden_sizes=hidden, input_size=ref_net.input_size,
                        activation=ref_net.activation,
                        encoder_name=ref_net.encoder_name,
                        output_mode=ref_net.output_mode)
        key = lambda i: f"hidden_layers.{i}"
    n_copied = 0
    if init_from:
        src = load_model(init_from)
        if type(src) is not type(stu) or src.activation != stu.activation:
            raise SystemExit(f"--init-from {init_from}: must be a {type(stu).__name__} "
                             f"with {stu.activation} activation")
        check_student(ref_net, src, f"--init-from {init_from}")
        ss, ds = src.state_dict(), stu.state_dict()
        for i in range(len(hidden)):
            kw, kb = key(i) + ".weight", key(i) + ".bias"
            if kw not in ss or ss[kw].shape != ds[kw].shape:
                break   # prefix only: a later match would sit on random predecessors
            ds[kw], ds[kb] = ss[kw].clone(), ss[kb].clone()
            n_copied += 1
        if n_copied == 0:
            raise SystemExit(f"--init-from {init_from}: no hidden layer matches "
                             f"(layer 0 is {tuple(ss[key(0) + '.weight'].shape)}, "
                             f"student needs {tuple(ds[key(0) + '.weight'].shape)})")
        stu.load_state_dict(ds)
    init = (f"{n_copied}/{len(hidden)} hidden layers from {os.path.basename(init_from)}, head fresh"
            if init_from else "random")
    print(f"student  {_describe(stu)}; init {init}")
    return stu


def _parse_bank_meta(d) -> dict:
    """Decode optional `meta` field written by `label_bank.rs` (bytes, uint8, or str)."""
    if "meta" not in d.files:
        return {}
    raw = d["meta"]
    try:
        if hasattr(raw, "dtype") and raw.dtype.kind == "u":
            text = bytes(raw.tolist()).decode("utf-8")
        elif hasattr(raw, "dtype") and raw.dtype.kind == "S":
            text = bytes(raw.tobytes()).rstrip(b"\x00").decode("utf-8")
        else:
            text = str(raw.item() if hasattr(raw, "item") else raw)
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _check_bank_mode(ref_net, p: str, d) -> str:
    """Validate bank mode metadata against `ref_net` and return a display label."""
    from tools.collect_positions import check_game_mode
    if "game_mode" in d.files:
        mode = str(d["game_mode"])
        if mode and mode != "?":
            try:
                check_game_mode(ref_net, mode)
            except SystemExit as err:
                raise SystemExit(f"{p}: {mode} bank, incompatible with net ({err})")
        return mode
    meta = _parse_bank_meta(d)
    meta_mode = str(meta.get("mode", "")).strip().lower()
    if meta_mode == "cubeful":
        if ref_net.output_mode == "prob5" or not ref_net.encoder_name.startswith("cubeful_"):
            raise SystemExit(f"{p}: cubeful ExIt bank requires a cubeful TDNetwork")
        return "cubeful-money"
    if meta_mode == "prob5":
        if ref_net.output_mode != "prob5":
            raise SystemExit(f"{p}: prob5 ExIt bank requires a ProbNetwork")
        return "cubeless-prob5"
    return meta_mode or "?"


def load_rows_np(
    paths,
    ref_net,
    *,
    use_bank_targets: bool = False,
    use_weights: bool = False,
    no_weights: bool = False,
    split=None,
):
    """Load bank(s) into NumPy float32 arrays.

    Supports both `tools/collect_positions.py` (`enc`, optional `tgt`) and
    `label_bank.rs` (`x`, `tgt`, optional `w`, `tag`, `meta`).

    Returns `(X_np, Y_np_or_None, W_np_or_None, md5s)`.
    """
    import numpy as np

    is_p5 = ref_net.output_mode == "prob5"
    encs, tgts, ws, md5s = [], [], [], []
    has_any_w = False

    for p in paths:
        with np.load(p, allow_pickle=False) as d:
            if "enc" in d.files:
                e = np.asarray(d["enc"], dtype=np.float32)
            elif "x" in d.files:
                e = np.asarray(d["x"], dtype=np.float32)
            else:
                raise SystemExit(f"{p}: missing 'enc' or 'x' feature array")
            if e.ndim != 2 or e.shape[1] != ref_net.input_size:
                raise SystemExit(
                    f"{p}: {e.shape[1] if e.ndim == 2 else '?'} features, "
                    f"model wants {ref_net.input_size}"
                )
            if not np.isfinite(e).all():
                raise SystemExit(f"{p}: non-finite values in feature matrix")

            mode = _check_bank_mode(ref_net, p, d)
            n_rows = len(e)
            if split is not None:
                split.add(d, e, mode)

            if use_bank_targets:
                if "tgt" not in d.files:
                    raise SystemExit(f"{p}: --use-bank-targets requires 'tgt' array in .npz")
                t = np.asarray(d["tgt"], dtype=np.float32)
                if is_p5:
                    if t.ndim != 2 or t.shape != (n_rows, 5):
                        raise SystemExit(
                            f"{p}: prob5 bank targets must have shape ({n_rows}, 5), got {t.shape}"
                        )
                    if not np.isfinite(t).all():
                        raise SystemExit(f"{p}: non-finite values in 'tgt'")
                    audit.check_targets(t, ref_net.output_mode)
                    t = np.clip(t, 0.0, 1.0)
                else:
                    if t.ndim == 2 and t.shape == (n_rows, 1):
                        t = t.reshape(n_rows)
                    if t.ndim != 1 or t.shape != (n_rows,):
                        raise SystemExit(
                            f"{p}: scalar bank targets must have shape ({n_rows},), got {t.shape}"
                        )
                    if not np.isfinite(t).all():
                        raise SystemExit(f"{p}: non-finite values in 'tgt'")
                    audit.check_targets(t, ref_net.output_mode)
                if split is not None and split.manifest:
                    if (str(d.get("perspective", "")) != "on-roll"
                            or str(d.get("unit", "")) != ref_net.output_mode):
                        raise ValueError("Frozen targets require on-roll perspective and matching unit")
                tgts.append(t)

            if not no_weights and "w" in d.files:
                w = np.asarray(d["w"], dtype=np.float32).reshape(-1)
                if w.shape != (n_rows,):
                    raise SystemExit(f"{p}: sample weights 'w' shape {w.shape} != ({n_rows},)")
                if not np.isfinite(w).all() or float(w.min()) < 0.0 or float(w.sum()) <= 0.0:
                    raise SystemExit(f"{p}: sample weights 'w' must be finite, >= 0, with positive sum")
                ws.append(w)
                has_any_w = True
            else:
                ws.append(np.ones(n_rows, dtype=np.float32))

            actor = str(d["model"]) if "model" in d.files else _parse_bank_meta(d).get("teacher", "bank")
            w_tag = " +w" if (not no_weights and "w" in d.files) else ""
            tgt_tag = " +tgt" if use_bank_targets else ""
            print(f"rows     {p}: {n_rows:,} ({mode}, {actor}{tgt_tag}{w_tag})", flush=True)
            encs.append(e)
            md5s.append(_npz_fingerprint(d, p))

    if use_weights and not has_any_w:
        raise SystemExit("--use-weights was set, but none of the input .npz banks contain a 'w' array")

    X = np.concatenate(encs, axis=0) if len(encs) > 1 else encs[0]
    if len(X) == 0:
        raise SystemExit("no rows")
    Y = (np.concatenate(tgts, axis=0) if len(tgts) > 1 else tgts[0]) if use_bank_targets else None
    W = (np.concatenate(ws, axis=0) if len(ws) > 1 else ws[0]) if has_any_w else None
    return X, Y, W, md5s


def load_rows(paths, teacher, device):
    """Backward-compatible helper returning `(X_tensor, md5s)`."""
    import torch
    X_np, _, _, md5s = load_rows_np(paths, teacher, use_bank_targets=False, no_weights=True)
    return torch.from_numpy(X_np).to(device), md5s


def teacher_labels(teacher, X, device):
    import numpy as np
    import torch
    from model import prob5_postprocess

    if str(device).lower() == "mlx":
        try:
            from puretd.training.mlx_trainer import mlx_teacher_labels
            x_np = (
                X.detach().cpu().numpy()
                if isinstance(X, torch.Tensor)
                else np.asarray(X, dtype=np.float32)
            )
            y_np = mlx_teacher_labels(teacher, x_np, chunk_size=LABEL_CHUNK)
            return torch.from_numpy(np.ascontiguousarray(y_np, dtype=np.float32))
        except Exception:
            device = torch.device("cpu")

    outs = []
    with torch.no_grad():
        for i in range(0, len(X), LABEL_CHUNK):
            o = teacher(X[i:i + LABEL_CHUNK].to(device))
            if teacher.output_mode == "prob5":
                if teacher.raw_logits:
                    o = torch.sigmoid(o)
                o = prob5_postprocess(o)
            outs.append(o)
    return torch.cat(outs, 0)


def _lr_at_step(lr0: float, lr1: float, step: int, total: int, schedule: str) -> float:
    frac = min(max(step, 0) / max(total - 1, 1), 1.0)
    if schedule == "cosine":
        return lr1 + 0.5 * (lr0 - lr1) * (1.0 + math.cos(math.pi * frac))
    return lr0 + (lr1 - lr0) * frac


def main(argv=None, *, _interrupt_guard=None):
    ap = argparse.ArgumentParser(
        description="Distil a student net from a teacher's 0-ply labels or "
                    "precomputed ExIt targets (.npz banks).")
    ap.add_argument("--teacher", default=None,
                    help="labelling net (.pt); optional with --use-bank-targets + --resume/--init-from")
    g = ap.add_mutually_exclusive_group(required=False)
    g.add_argument("--hidden", help="fresh student, e.g. 512 or 512,512")
    g.add_argument("--resume", help="continue an existing student (.pt)")
    ap.add_argument("--init-from", default=None,
                    help="with --hidden: copy the leading shape-matching hidden layers "
                         "from this checkpoint")
    ap.add_argument("--rows", nargs="+", required=True, metavar="NPZ",
                    help="position banks (.npz)")
    ap.add_argument("--use-bank-targets", action="store_true",
                    help="train directly on precomputed 'tgt' in .npz banks "
                         "(skips teacher forward; compatible with label_bank.rs)")
    ap.add_argument("--use-weights", action="store_true",
                    help="require and apply per-row sample weights 'w' from .npz "
                         "(by default 'w' is applied automatically whenever present)")
    ap.add_argument("--no-weights", action="store_true",
                    help="ignore per-row sample weights 'w' even when present in .npz")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3, help="Adam starting LR")
    ap.add_argument("--end-lr", type=float, default=1e-5, help="Adam ending LR")
    ap.add_argument("--lr-schedule", choices=("linear", "cosine"), default="linear",
                    help="per-step LR decay schedule (default: linear)")
    ap.add_argument("--grad-clip", type=float, default=None,
                    help="max gradient L2 norm (default: 1.0 with --use-bank-targets, "
                         "else disabled; 0 disables)")
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--val-frac", type=float, default=0.02,
                    help="validation game fraction (legacy banks use rows). Any positive value uses the full frozen validation split. Zero disables validation")
    ap.add_argument("--device", default=None,
                    help="default: cuda if available, else cpu; pass 'mlx' for Apple Silicon MLX GPU")
    ap.add_argument("--amp-bf16", action="store_true",
                    help="Opt-in BF16 matmuls on MLX GPU (FP32 master weights, loss, and Adam)")
    ap.add_argument("--rows-on-cpu", action="store_true",
                    help="keep the rows in host memory and copy each minibatch to --device "
                         "(for banks that do not fit in VRAM)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every-minutes", type=float, default=15.0, metavar="MIN",
                    help="Time-based autosave interval in minutes (writes checkpoint + "
                         ".resume.pt sidecar; 0 disables)")
    ap.add_argument("--resume-state", default=None, metavar="PATH",
                    help="Resume weights, Adam optimizer state, and exact LR/epoch "
                         "schedule from a .resume.pt sidecar")
    ap.add_argument("--auto-resume", action="store_true",
                    help="Automatically resume from <out>.resume.pt if it exists")
    ap.add_argument("--metrics-log", default=None,
                    help="Path to write JSONL telemetry (or set BG_METRICS_LOG)")
    ap.add_argument("--out", required=True)
    from tools.bank_split import BankSplit, read_split, split_arguments
    split_arguments(ap)
    ap.add_argument("--coverage-plan", help="JSON file of frozen model scope and minimum support")
    a = ap.parse_args(argv)

    if a.epochs < 1 or a.batch < 1:
        raise SystemExit("--epochs and --batch must be >= 1")
    if not 0 <= a.val_frac < 1:
        raise SystemExit("--val-frac must be in [0, 1)")
    if a.init_from and not a.hidden:
        raise SystemExit("--init-from needs --hidden")
    if a.use_weights and a.no_weights:
        raise SystemExit("--use-weights and --no-weights are mutually exclusive")
    if not a.use_bank_targets and not a.teacher:
        raise SystemExit("--teacher is required unless --use-bank-targets is set")
    if not (a.hidden or a.resume or a.resume_state):
        raise SystemExit("one of --hidden, --resume, or --resume-state is required")
    if a.use_bank_targets and not a.teacher and not (a.resume or a.init_from or a.resume_state):
        raise SystemExit("--use-bank-targets without --teacher requires --resume, --init-from, or --resume-state")
    if os.path.exists(a.out):
        raise SystemExit(f"refusing to overwrite {a.out}")

    import numpy as np
    import torch
    import torch.nn.functional as F
    from model import load_model, prob5_postprocess, prob5_to_equity
    from trainer import (
        AsyncCheckpointWriter, _unique_ckpt_path, build_optimizer,
        build_resume_payload_shared, snapshot_model_payload,
    )

    raw_dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_mlx = (str(raw_dev).lower() == "mlx")
    dev = torch.device("cpu") if use_mlx else torch.device(raw_dev)
    xdev = torch.device("cpu") if (a.rows_on_cpu or use_mlx) else dev

    if a.grad_clip is None:
        clip_val = 1.0 if a.use_bank_targets else None
    else:
        clip_val = float(a.grad_clip) if a.grad_clip > 0.0 else None

    torch.manual_seed(a.seed)

    teacher = None
    if a.teacher:
        teacher = load_model(a.teacher).to(dev).eval()
        ref_net = teacher
        print(f"teacher  {a.teacher}: {_describe(teacher)}; device {raw_dev}")
    elif a.resume:
        ref_net = load_model(a.resume)
        print(f"bank-tgt mode (no teacher); reference from --resume {a.resume}; device {raw_dev}")
    elif a.init_from:
        ref_net = load_model(a.init_from)
        print(f"bank-tgt mode (no teacher); reference from --init-from {a.init_from}; device {raw_dev}")
    else:
        _pre_rs = load_resume_state(a.resume_state)
        ref_net = build_network_from_meta(_pre_rs["model_meta"])
        print(f"bank-tgt mode (no teacher); reference from --resume-state {a.resume_state}; device {raw_dev}")

    is_p5 = ref_net.output_mode == "prob5"
    if a.resume:
        stu = load_model(a.resume)
        check_student(ref_net, stu, f"--resume {a.resume}")
        print(f"student  {a.resume}: {_describe(stu)} (resumed)")
    elif a.hidden:
        stu = build_student(ref_net, parse_hidden(a.hidden), a.init_from)
    else:
        _pre_rs = load_resume_state(a.resume_state)
        stu = build_network_from_meta(_pre_rs["model_meta"])
        print(f"student  from --resume-state {a.resume_state}: {_describe(stu)}")

    sidecar_path = resume_sidecar_path(a.out)
    resume_state = None
    resume_state_src = None
    if a.resume_state:
        resume_state_src = a.resume_state
    elif a.auto_resume and os.path.isfile(sidecar_path):
        resume_state_src = sidecar_path

    start_epoch = 0
    prior_elapsed_s = 0.0
    if resume_state_src:
        resume_state = load_resume_state(resume_state_src)
        validate_resume_model_meta(stu, resume_state, resume_state_src)
        stu.load_state_dict(resume_state["model_state_dict"])
        _rs = resume_state.get("schedule") or {}
        start_epoch = int(_rs.get("epoch_done", 0))
        prior_elapsed_s = float(_rs.get("elapsed_s", 0.0))
        print(
            f"resumed  sidecar {resume_state_src}: epoch {start_epoch}/{a.epochs}, "
            f"opt_step={(resume_state.get('optimizer_state') or {}).get('step', 0)}",
            flush=True,
        )

    split = BankSplit(read_split(a))
    X_np, Y_np, W_np, rows_md5 = load_rows_np(
        # Grouping is global, including games duplicated across banks.
        a.rows,
        ref_net,
        use_bank_targets=a.use_bank_targets,
        use_weights=a.use_weights,
        no_weights=a.no_weights,
        split=split,
    )
    use_w = W_np is not None
    vi_np, ti_np, split_report = split.indices(X_np, a.val_frac, a.seed)
    plan = None
    if a.coverage_plan:
        with open(a.coverage_plan) as stream:
            plan = json.load(stream)
        if not isinstance(plan, dict):
            raise ValueError("Missing coverage plan")
    split_report["coverage"] = audit.preflight(split, X_np, ti_np, vi_np, W_np, plan)
    split.check_lineage(split_report, a, resume_state, stu, teacher, vi_np)
    diagnostic = split_report["status"] in ("unvalidated-legacy", "unverified-warm-start")
    score_name = "unvalidated_loss" if diagnostic else "val_loss"

    def score_metrics(loss, mae):
        # The dashboard treats val_loss as independent validation.
        if diagnostic:
            return dict(diagnostic_loss=float(loss), diagnostic_mae=float(mae))
        return dict(val_loss=float(loss), val_mae=float(mae))

    teacher_md5 = _md5(a.teacher) if a.teacher else None
    identity = hashlib.sha256()
    for array in (X_np, Y_np, W_np, ti_np, vi_np):
        if array is not None:
            identity.update(str((array.shape, array.dtype)).encode())
            identity.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    identity.update(json.dumps([split_report, rows_md5, a.seed,
                                teacher_md5 if not a.use_bank_targets else None],
                               sort_keys=True).encode())
    split_report["bank_sha256"] = identity.hexdigest()
    print("split   ", json.dumps(split_report, sort_keys=True), flush=True)
    if resume_state is not None and (resume_state.get("tool") != "distill" or
            resume_state.get("train_params", {}).get("bank_split") != split_report):
        raise ValueError("Distillation bank, split or teacher changed since the checkpoint")
    nv = len(vi_np)
    n = nv + len(ti_np)
    if n != len(X_np):
        # Drop exclusions before either labelling path sees them.
        selected = np.concatenate((vi_np, ti_np))
        X_np = X_np[selected]
        if Y_np is not None:
            Y_np = Y_np[selected]
        if W_np is not None:
            W_np = W_np[selected]
        vi_np, ti_np = np.arange(nv), np.arange(nv, n)
    del split

    t0 = time.perf_counter()
    X_tr_mx = Y_tr_mx = W_tr_mx = None
    X_val_mx = Y_val_mx = W_val_mx = None
    if use_mlx:
        from puretd.training.mlx_trainer import (
            MlxDistillTrainer, _from_numpy_zero_copy, _import_mlx,
            mlx_teacher_labels,
        )
        mx, _, _ = _import_mlx()
        X_all_mx = _from_numpy_zero_copy(mx, X_np)
        if a.use_bank_targets:
            assert Y_np is not None
            Y_all_mx = _from_numpy_zero_copy(mx, Y_np)
        else:
            Y_all_mx = mlx_teacher_labels(
                teacher, X_all_mx, chunk_size=LABEL_CHUNK, return_mx=True,
            )
            audit.check_targets(np.asarray(Y_all_mx), ref_net.output_mode, bounded=False)
        ti_mx = mx.array(np.ascontiguousarray(ti_np, dtype=np.int32))
        vi_mx = mx.array(np.ascontiguousarray(vi_np, dtype=np.int32))
        X_tr_mx = X_all_mx[ti_mx]
        Y_tr_mx = Y_all_mx[ti_mx]
        X_val_mx = X_all_mx[vi_mx]
        Y_val_mx = Y_all_mx[vi_mx]
        if use_w:
            W_all_mx = _from_numpy_zero_copy(mx, W_np)
            W_tr_mx = W_all_mx[ti_mx]
            W_val_mx = W_all_mx[vi_mx]
            mx.eval(X_tr_mx, Y_tr_mx, W_tr_mx, X_val_mx, Y_val_mx, W_val_mx)
            del W_all_mx
        else:
            mx.eval(X_tr_mx, Y_tr_mx, X_val_mx, Y_val_mx)
        # Immediately release host NumPy buffers now that split arrays are resident on MLX.
        del X_all_mx, Y_all_mx, ti_mx, vi_mx, X_np, Y_np, W_np
    elif a.use_bank_targets:
        assert Y_np is not None
    else:
        X_for_lbl = torch.from_numpy(X_np).to(xdev)
        Y_t = teacher_labels(teacher, X_for_lbl, dev)
        Y_np = Y_t.detach().cpu().numpy()
        audit.check_targets(Y_np, ref_net.output_mode, bounded=False)
        del X_for_lbl, Y_t

    lbl_src = "bank targets" if a.use_bank_targets else "teacher 0-ply"
    print(
        f"labels   {n:,} rows ({lbl_src}, weights={'on' if use_w else 'off'}, "
        f"sched={a.lr_schedule}, clip={clip_val}) in {time.perf_counter() - t0:.1f}s; "
        f"train {len(ti_np):,} val {nv:,}",
        flush=True,
    )
    unit = "mP" if ref_net.output_mode == "probability" else "mEq"
    steps_per_epoch = (len(ti_np) + a.batch - 1) // a.batch
    total = steps_per_epoch * a.epochs

    args_list = sys.argv[1:] if argv is None else list(argv)
    mlog = MetricsLogger(a.metrics_log, tool="distill")
    mlog.run_start(
        game_mode="cubeless-prob5" if is_p5 else (
            "cubeful-money" if ref_net.encoder_name.startswith("cubeful_") else ref_net.output_mode
        ),
        output_mode=ref_net.output_mode,
        hidden_sizes=list(stu.hidden_sizes),
        input_size=stu.input_size,
        encoder=stu.encoder_name,
        device=raw_dev,
        bank_split=split_report,
        total_epochs=a.epochs,
        train_rows=int(len(ti_np)),
        val_rows=int(nv),
        batch_size=a.batch,
        lr=a.lr,
        end_lr=a.end_lr,
        lr_schedule=a.lr_schedule,
        grad_clip=clip_val,
        use_bank_targets=a.use_bank_targets,
        use_weights=use_w,
        base_ckpt=a.resume or a.init_from or a.teacher,
        save_path=a.out,
        resumed_from=resume_state_src,
        resumed_epochs=start_epoch,
        argv=["tools/distill.py", *args_list],
    )

    # Compute static input checkpoint MD5s once rather than on every autosave.
    ref_ckpt_md5s = {
        k: _md5(getattr(a, k))
        for k in ("init_from", "resume")
        if getattr(a, k)
    }

    def _base_train_params(cur_val: float, cur_mae: float) -> dict:
        tp_d = {
            "argv": " ".join(["tools/distill.py", *args_list]),
            "rows": [os.path.basename(p) for p in a.rows],
            "rows_md5": rows_md5,
            "bank_split": split_report,
            "n_rows": n,
            "n_train": int(len(ti_np)),
            "n_val": int(nv),
            "epochs": a.epochs,
            "lr": a.lr,
            "end_lr": a.end_lr,
            "lr_schedule": a.lr_schedule,
            "grad_clip": clip_val,
            "use_bank_targets": bool(a.use_bank_targets),
            "use_weights": bool(use_w),
            "device": raw_dev,
            "batch": a.batch,
            "seed": a.seed,
            "val_loss": cur_val,
            "val_mae": cur_mae,
            "val_mae_unit": unit,
        }
        if a.teacher:
            tp_d["teacher"] = os.path.basename(a.teacher)
            tp_d["teacher_md5"] = teacher_md5
        for k in ("init_from", "resume"):
            if getattr(a, k):
                tp_d[k] = os.path.basename(getattr(a, k))
                tp_d[k + "_md5"] = ref_ckpt_md5s[k]
        if resume_state_src:
            tp_d["resumed_from_state"] = os.path.basename(resume_state_src)
        return tp_d

    t0_train = time.perf_counter()
    order_gen = torch.Generator().manual_seed(a.seed)
    for _ in range(start_epoch):
        torch.randperm(len(ti_np), generator=order_gen)
    val = mae = float("nan")
    val0 = mae0 = float("nan")
    interrupted = False
    interrupt_ckpt = None
    last_ep_done = start_epoch
    autosave_interval_s = (
        float(a.save_every_minutes) * 60.0
        if (a.save_every_minutes and a.save_every_minutes > 0.0)
        else 0.0
    )

    from contextlib import nullcontext
    guard_ctx = nullcontext(_interrupt_guard) if _interrupt_guard is not None else InterruptGuard("distill")
    ckpt_writer = AsyncCheckpointWriter()

    try:
        with guard_ctx as iguard:
            if use_mlx:
                mlx_tr = MlxDistillTrainer(
                    stu,
                    lr=a.lr,
                    end_lr=a.end_lr,
                    total_steps=total,
                    lr_schedule=a.lr_schedule,
                    grad_clip=clip_val,
                    amp_bf16=a.amp_bf16,
                )
                if resume_state is not None and resume_state.get("optimizer_state"):
                    mlx_tr.load_optimizer_state(resume_state["optimizer_state"])
                print(
                    f"  MLX GPU distill: ON (mx.compile, K={mlx_tr.superstep_k}, "
                    f"eval_every={mlx_tr.eval_every}"
                    + (", amp=bf16" if mlx_tr.amp_bf16 else "")
                    + (", unweighted" if not use_w else "")
                    + ")",
                    flush=True,
                )
                val0, mae0 = mlx_tr.evaluate(X_val_mx, Y_val_mx, W_val_mx, chunk_size=LABEL_CHUNK)
                val, mae = val0, mae0
                print(f"epoch {start_epoch:3d}/{a.epochs}  {score_name}={val0:.5f}  mae={mae0:.1f} {unit}", flush=True)
                t0_train = time.perf_counter()
                last_autosave_t = t0_train

                def _save_mlx_sidecar(
                    ckpt_p: str,
                    ep_done: int,
                    el_total: float,
                    *,
                    blocking: bool = False,
                ) -> str:
                    mlx_tr.sync_to_torch(stu)
                    tp_snap = _base_train_params(val, mae)
                    model_payload = snapshot_model_payload(stu, train_params=tp_snap)
                    resume_payload = build_resume_payload_shared(
                        tool="distill",
                        net=stu,
                        state_dict=model_payload["state_dict"],
                        optimizer_state=mlx_tr.export_optimizer_state(),
                        schedule={
                            "epoch_done": int(ep_done),
                            "total_epochs": int(a.epochs),
                            "episodes_done": int(ep_done),
                            "total_episodes": int(a.epochs),
                            "step_done": int(ep_done * steps_per_epoch),
                            "lr": float(a.lr),
                            "end_lr": float(a.end_lr),
                            "lr_schedule": a.lr_schedule,
                            "batch_size": int(a.batch),
                            "grad_clip": clip_val,
                            "seed": int(a.seed),
                            "elapsed_s": float(el_total),
                        },
                        paths={
                            "save_path": a.out,
                            "latest_ckpt": ckpt_p,
                            "metrics_log": mlog.path,
                            "run_id": mlog.run_id,
                            "argv": ["tools/distill.py", *args_list],
                        },
                        train_params=tp_snap,
                    )
                    ckpt_writer.submit(ckpt_p, model_payload, sidecar_path, resume_payload)
                    if blocking:
                        ckpt_writer.flush()
                    return sidecar_path

                for ep in range(start_epoch + 1, a.epochs + 1):
                    order_np = torch.randperm(
                        len(ti_np), dtype=torch.int32, generator=order_gen
                    ).numpy()
                    train_loss, val, mae = mlx_tr.train_epoch_and_evaluate(
                        X_tr_mx, Y_tr_mx, W_tr_mx, order_np, a.batch,
                        X_val_mx, Y_val_mx, W_val_mx, chunk_size=LABEL_CHUNK,
                    )
                    cur_lr = _lr_at_step(
                        a.lr, a.end_lr, ep * steps_per_epoch, total, a.lr_schedule
                    )
                    last_ep_done = ep
                    el = prior_elapsed_s + (time.perf_counter() - t0_train)
                    eta = el / ep * (a.epochs - ep)
                    print(
                        f"epoch {ep:3d}/{a.epochs}  lr={cur_lr:.2e}  train={train_loss:.5f}  "
                        f"{score_name}={val:.5f}  mae={mae:.1f} {unit}  {el:.1f}s "
                        f"(eta {eta:.0f}s)",
                        flush=True,
                    )
                    mlog.epoch(
                        epoch=ep,
                        total_epochs=a.epochs,
                        loss=float(train_loss),
                        **score_metrics(val, mae),
                        val_mae_unit=unit,
                        lr=float(cur_lr),
                        elapsed_s=round(el, 3),
                        eta_s=round(eta, 2),
                        train_rows=int(len(ti_np)),
                        val_rows=int(nv),
                    )
                    if iguard.requested and ep < a.epochs:
                        interrupted = True
                        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
                        _root, _ext = os.path.splitext(a.out)
                        interrupt_ckpt = ckpt_writer.reserve_unique_path(
                            f"{_root}_interrupt_ep{ep}{_ext or '.pt'}"
                        )
                        saved_sc = _save_mlx_sidecar(interrupt_ckpt, ep, el, blocking=True)
                        print(f"  -> interrupt checkpoint saved: {interrupt_ckpt} (resume state: {saved_sc})", flush=True)
                        mlog.checkpoint(path=interrupt_ckpt, epoch=ep, episodes=ep, kind="interrupt", resume_state_path=saved_sc)
                        break
                    if (
                        autosave_interval_s > 0.0
                        and (time.perf_counter() - last_autosave_t) >= autosave_interval_s
                        and ep < a.epochs
                    ):
                        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
                        _root, _ext = os.path.splitext(a.out)
                        as_ckpt = ckpt_writer.reserve_unique_path(
                            f"{_root}_autosave_ep{ep}{_ext or '.pt'}"
                        )
                        saved_sc = _save_mlx_sidecar(as_ckpt, ep, el, blocking=False)
                        print(f"  -> timed autosave: {as_ckpt} (resume state: {saved_sc})", flush=True)
                        mlog.checkpoint(path=as_ckpt, epoch=ep, episodes=ep, kind="autosave", resume_state_path=saved_sc)
                        last_autosave_t = time.perf_counter()

                if not interrupted:
                    mlx_tr.sync_to_torch(stu)
            else:
                stu = stu.to(dev)
                X = torch.from_numpy(X_np).to(xdev)
                Y = torch.from_numpy(Y_np).to(dev)
                W = torch.from_numpy(W_np).to(dev) if use_w else None
                del X_np, Y_np, W_np
                vi = torch.from_numpy(vi_np).to(xdev)
                ti = torch.from_numpy(ti_np).to(xdev)
                vi_dev = vi.to(dev) if xdev != dev else vi

                def loss_fn(pred, y, w=None):
                    if is_p5:
                        if stu.raw_logits:
                            elem = F.binary_cross_entropy_with_logits(pred, y, reduction="none")
                        else:
                            elem = F.binary_cross_entropy(pred, y, reduction="none")
                        per_row = elem.mean(dim=-1)
                    else:
                        per_row = (pred - y) ** 2
                    if w is None:
                        return per_row.mean()
                    return (per_row * w).sum() / w.sum().clamp_min(1e-12)

                def evaluate():
                    """(val loss, mean |student - target| x 1000) on the held-out rows."""
                    if nv == 0:
                        return float("nan"), float("nan")
                    stu.eval()
                    ls = wt = ae = 0.0
                    with torch.no_grad():
                        for i in range(0, nv, LABEL_CHUNK):
                            idx_x = vi[i:i + LABEL_CHUNK]
                            idx_y = vi_dev[i:i + LABEL_CHUNK]
                            p = stu(X[idx_x].to(dev))
                            y = Y[idx_y]
                            if W is not None:
                                wb = W[idx_y]
                                w_sum = float(wb.sum())
                                ls += float(loss_fn(p, y, wb)) * w_sum
                                wt += w_sum
                            else:
                                ls += float(loss_fn(p, y)) * len(idx_x)
                                wt += len(idx_x)
                            if is_p5:
                                if stu.raw_logits:
                                    p = torch.sigmoid(p)
                                p, y = prob5_to_equity(prob5_postprocess(p)), prob5_to_equity(y)
                            ae += float((p - y).abs().sum())
                    stu.train()
                    return ls / max(wt, 1e-12), 1000.0 * ae / nv

                opt = build_optimizer(torch.optim.Adam, stu.parameters(), lr=a.lr, device=dev)
                if resume_state is not None and resume_state.get("optimizer_state"):
                    apply_torch_optimizer_state(opt, stu, resume_state["optimizer_state"])
                step = (
                    int((resume_state.get("schedule") or {}).get("step_done", start_epoch * steps_per_epoch))
                    if resume_state is not None else 0
                )
                lr = _lr_at_step(a.lr, a.end_lr, step, total, a.lr_schedule)
                val0, mae0 = evaluate()
                val, mae = val0, mae0
                print(f"epoch {start_epoch:3d}/{a.epochs}  {score_name}={val0:.5f}  mae={mae0:.1f} {unit}", flush=True)
                t0_train = time.perf_counter()
                last_autosave_t = t0_train

                def _save_torch_sidecar(
                    ckpt_p: str,
                    ep_done: int,
                    step_done: int,
                    el_total: float,
                    *,
                    blocking: bool = False,
                ) -> str:
                    tp_snap = _base_train_params(val, mae)
                    model_payload = snapshot_model_payload(stu, train_params=tp_snap)
                    resume_payload = build_resume_payload_shared(
                        tool="distill",
                        net=stu,
                        state_dict=model_payload["state_dict"],
                        optimizer_state=extract_torch_optimizer_state(opt, stu),
                        schedule={
                            "epoch_done": int(ep_done),
                            "total_epochs": int(a.epochs),
                            "episodes_done": int(ep_done),
                            "total_episodes": int(a.epochs),
                            "step_done": int(step_done),
                            "lr": float(a.lr),
                            "end_lr": float(a.end_lr),
                            "lr_schedule": a.lr_schedule,
                            "batch_size": int(a.batch),
                            "grad_clip": clip_val,
                            "seed": int(a.seed),
                            "elapsed_s": float(el_total),
                        },
                        paths={
                            "save_path": a.out,
                            "latest_ckpt": ckpt_p,
                            "metrics_log": mlog.path,
                            "run_id": mlog.run_id,
                            "argv": ["tools/distill.py", *args_list],
                        },
                        train_params=tp_snap,
                    )
                    ckpt_writer.submit(ckpt_p, model_payload, sidecar_path, resume_payload)
                    if blocking:
                        ckpt_writer.flush()
                    return sidecar_path

                acc_dtype = torch.float32 if dev.type == "mps" else torch.float64
                for ep in range(start_epoch + 1, a.epochs + 1):
                    order = ti[torch.randperm(len(ti), generator=order_gen).to(xdev)]
                    run = torch.zeros((), dtype=acc_dtype, device=dev)
                    for i in range(0, len(order), a.batch):
                        lr = _lr_at_step(a.lr, a.end_lr, step, total, a.lr_schedule)
                        for pg in opt.param_groups:
                            pg["lr"] = lr
                        idx_x = order[i:i + a.batch]
                        idx_y = idx_x.to(dev) if xdev != dev else idx_x
                        wb = W[idx_y] if W is not None else None
                        loss = loss_fn(stu(X[idx_x].to(dev)), Y[idx_y], wb)
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        if clip_val is not None:
                            torch.nn.utils.clip_grad_norm_(stu.parameters(), clip_val)
                        opt.step()
                        run += loss.detach().to(acc_dtype) * len(idx_x)
                        step += 1
                    train_loss = float(run.item()) / len(ti)
                    val, mae = evaluate()
                    last_ep_done = ep
                    el = prior_elapsed_s + (time.perf_counter() - t0_train)
                    eta = el / ep * (a.epochs - ep)
                    print(
                        f"epoch {ep:3d}/{a.epochs}  lr={lr:.2e}  train={train_loss:.5f}  "
                        f"{score_name}={val:.5f}  mae={mae:.1f} {unit}  {el:.1f}s "
                        f"(eta {eta:.0f}s)",
                        flush=True,
                    )
                    mlog.epoch(
                        epoch=ep,
                        total_epochs=a.epochs,
                        loss=float(train_loss),
                        **score_metrics(val, mae),
                        val_mae_unit=unit,
                        lr=float(lr),
                        elapsed_s=round(el, 3),
                        eta_s=round(eta, 2),
                        train_rows=int(len(ti)),
                        val_rows=int(nv),
                    )
                    if iguard.requested and ep < a.epochs:
                        interrupted = True
                        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
                        _root, _ext = os.path.splitext(a.out)
                        interrupt_ckpt = ckpt_writer.reserve_unique_path(
                            f"{_root}_interrupt_ep{ep}{_ext or '.pt'}"
                        )
                        saved_sc = _save_torch_sidecar(interrupt_ckpt, ep, step, el, blocking=True)
                        print(f"  -> interrupt checkpoint saved: {interrupt_ckpt} (resume state: {saved_sc})", flush=True)
                        mlog.checkpoint(path=interrupt_ckpt, epoch=ep, episodes=ep, kind="interrupt", resume_state_path=saved_sc)
                        break
                    if (
                        autosave_interval_s > 0.0
                        and (time.perf_counter() - last_autosave_t) >= autosave_interval_s
                        and ep < a.epochs
                    ):
                        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
                        _root, _ext = os.path.splitext(a.out)
                        as_ckpt = ckpt_writer.reserve_unique_path(
                            f"{_root}_autosave_ep{ep}{_ext or '.pt'}"
                        )
                        saved_sc = _save_torch_sidecar(as_ckpt, ep, step, el, blocking=False)
                        print(f"  -> timed autosave: {as_ckpt} (resume state: {saved_sc})", flush=True)
                        mlog.checkpoint(path=as_ckpt, epoch=ep, episodes=ep, kind="autosave", resume_state_path=saved_sc)
                        last_autosave_t = time.perf_counter()

        ckpt_writer.flush()

        if interrupted:
            el_int = time.perf_counter() - t0_train
            print(
                f"Interrupted cleanly at epoch {last_ep_done}/{a.epochs}. "
                f"Resume with --auto-resume or --resume-state {sidecar_path}",
                flush=True,
            )
            mlog.run_end(
                status="interrupted",
                elapsed_s=round(el_int, 3),
                epoch_done=last_ep_done,
                episodes_done=last_ep_done,
                resume_state_path=sidecar_path,
                final_checkpoint=interrupt_ckpt,
            )
            return {
                "interrupted": True,
                "bank_split": split_report,
                "epoch_done": last_ep_done,
                "val_loss0": val0,
                "val_mae0": mae0,
                "val_loss": val,
                "val_mae": mae,
                "interrupt_ckpt": interrupt_ckpt,
                "resume_state_path": sidecar_path,
            }

        tp = _base_train_params(val, mae)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        final_out = _unique_ckpt_path(a.out)
        stu.cpu().save(final_out, train_params=tp)
        remove_resume_state(sidecar_path)
        if resume_state_src and resume_state_src != sidecar_path:
            remove_resume_state(resume_state_src)
        if final_out != a.out:
            print(f"NOTE: {a.out} appeared during training -- saved to {final_out} instead (never overwrite).")
        print(f"saved    {final_out}  {score_name}={val:.5f}  mae={mae:.1f} {unit}")
        mlog.checkpoint(path=final_out, epoch=a.epochs, kind="final")
        mlog.run_end(
            status="ok",
            elapsed_s=round(time.perf_counter() - t0_train, 3),
            epochs=a.epochs,
            **score_metrics(val, mae),
            final_checkpoint=final_out,
        )
        return {
            "val_loss0": val0,
            "val_mae0": mae0,
            "val_loss": val,
            "val_mae": mae,
            "saved_path": final_out,
            "bank_split": split_report,
        }
    except BaseException as e:
        mlog.run_end(
            status="error",
            elapsed_s=round(time.perf_counter() - t0_train, 3),
            error=str(e),
        )
        raise
    finally:
        try:
            ckpt_writer.close()
        finally:
            mlog.close()


if __name__ == "__main__":
    main()
