"""Validate TD recovery before starting a collector or opening a metrics log."""

import argparse
import math
import os

from tools.metrics_log import load_resume_state, resume_sidecar_path, validate_resume_model_meta


# Only settings that affect the training recipe belong here. Device, logging
# and collector placement can change when resuming on another machine.
_TD_FIELDS = (
    "num_episodes", "episodes_per_round", "epochs_per_round", "batch_size",
    "lr", "end_lr", "warmup_cycles", "seed", "grad_clip", "oneply",
    "max_episode_plies", "amp_bf16",
)
_BATCH_FIELDS = ("game_mode", "jacoby", "cube_plies", "oneply_acting",
                 "boltzmann_temp", "optimizer", "momentum")
_PROB_FIELDS = ("pw_weight", "mse", "replay_rounds", "online_swa_tail")


def parse_td_args(parser: argparse.ArgumentParser, tool: str):
    """Distinguish omitted options from explicit values equal to CLI defaults."""
    fields = _TD_FIELDS + (_BATCH_FIELDS if tool == "train_batch" else _PROB_FIELDS)
    fields += ("output_mode", "encoder") if tool == "train_batch" else ("activation", "raw_logits")
    missing = object()
    args = parser.parse_args(namespace=argparse.Namespace(**dict.fromkeys(fields, missing)))
    explicit = set()
    for name in fields:
        if getattr(args, name) is missing:
            setattr(args, name, parser.get_default(name))
        else:
            explicit.add(name)
    if getattr(args, "oneply_acting", False):
        args.oneply = True
        explicit.add("oneply")
    source = args.resume_state
    if args.auto_resume and not source and args.save and not os.path.isdir(args.save):
        candidate = resume_sidecar_path(args.save)
        if os.path.isfile(candidate):
            source = candidate
    state = restore_td_args(args, explicit, tool, source) if source else None
    if tool == "train_batch" and not args.game_mode:
        parser.error("--game-mode is required for a new run or a legacy state without a mode")
    if args.num_episodes is None:
        parser.error("--num-episodes is required for a new run")
    return args, explicit, state, source


def td_progress(state, total: int, size: int) -> tuple[int, int, int]:
    """A checkpoint represents a completed round, possibly a short final one."""
    if type(total) is not int or type(size) is not int or total <= 0 or size <= 0:
        raise ValueError("--num-episodes and --episodes-per-round must be positive integers")
    sched = state["schedule"] if state is not None else {}
    done = sched.get("episodes_done") if state is not None else 0
    start = sched.get("round_idx") if state is not None else 0
    if (type(done) is not int or type(start) is not int or not 0 <= done <= total
            or start != (done + size - 1) // size or (done != total and done % size)
            or (state is not None and (sched.get("total_episodes") != total
                                        or sched.get("episodes_per_round") != size))):
        raise ValueError("Inconsistent resume progress or missing schedule fields. "
                         "Check episodes_done, round_idx, total_episodes and episodes_per_round.")
    return done, start, start + (total - done + size - 1) // size


def restore_td_args(args, explicit, tool, source):
    """Validate the recipe before creating workers, optimizers or telemetry."""
    state = load_resume_state(source)
    if state.get("tool") != tool:
        raise ValueError(f"{source} belongs to {state.get('tool')!r}, expected {tool}")
    schedule = state.get("schedule")
    if not isinstance(schedule, dict):
        raise ValueError(f"Missing schedule in {source}")
    params = state.get("train_params") or {}
    meta = state.get("model_meta") or {}
    base = next((getattr(args, name, None) for name in (
        "resume", "expand", "expand_depth", "warm_start_equity", "warm_start_cubeful",
        "warm_start_equity_trunk") if getattr(args, name, None)), None)
    if base and (getattr(args, "resume_state", None) or
                 (params.get("base_ckpt") and os.path.basename(base) != params["base_ckpt"])):
        raise ValueError("Conflicting initialization checkpoint. Resume the sidecar alone "
                         "or start a new run with --resume and a separate output.")
    opt = state.get("optimizer_state") or {}
    if opt.get("type") not in (("adam", "sgd") if tool == "train_batch" else ("adam",)):
        raise ValueError(f"Missing or incompatible optimizer in {source}")
    if params.get("optimizer", opt["type"]) != opt["type"]:
        raise ValueError("Inconsistent optimizer metadata in resume state")
    if tool == "train_prob5" and params.get("game_mode", "cubeless-prob5") != "cubeless-prob5":
        raise ValueError("Incompatible Prob5 game mode")
    # Legacy v1 sidecars sometimes omitted round size. Before the final
    # round every completed round must be full, so the ratio is exact.
    if type(schedule.get("total_episodes")) is not int or "lr" not in schedule:
        raise ValueError(f"Missing or invalid total_episodes or lr in {source}")
    if "episodes_per_round" not in schedule:
        done, start = schedule.get("episodes_done"), schedule.get("round_idx")
        if "episodes_per_round" in params:
            schedule["episodes_per_round"] = params["episodes_per_round"]
        elif (type(done) is int and type(start) is int and start > 0
              and 0 < done < schedule.get("total_episodes", 0) and done % start == 0):
            schedule["episodes_per_round"] = done // start
        else:
            raise ValueError(f"Cannot determine legacy episodes_per_round in {source}")
    saved = {**params, **schedule, "optimizer": opt["type"]}
    fields = _TD_FIELDS + (_BATCH_FIELDS if tool == "train_batch" else _PROB_FIELDS)
    for name in fields:
        key = {"num_episodes": "total_episodes", "mse": "use_mse"}.get(name, name)
        param_key = "num_episodes" if name == "num_episodes" else key
        if key in schedule and param_key in params and params[param_key] != schedule[key]:
            raise ValueError(f"Inconsistent {name} between training parameters and schedule in {source}")
        if key not in saved:
            continue  # Older v1 records did not persist every optional setting.
        value = saved[key]
        if tool == "train_prob5" and name == "grad_clip" and value is None:
            value = 0.0
        if name in explicit and getattr(args, name) != value:
            flag = "--" + name.replace("_", "-")
            raise ValueError(f"{source} requires {flag}={value!r}, got {getattr(args, name)!r}. "
                             "Use --resume with a weights checkpoint for a new schedule.")
        setattr(args, name, value)
    if tool == "train_batch":
        from puretd.training.train_cli import apply_cubeful_money_upgrades

        # Older sidecars sometimes recorded the cubeful encoder but no mode.
        if args.game_mode is None and meta.get("encoder_name", "").startswith("cubeful_"):
            args.game_mode = "cubeful-money"
        if args.game_mode not in ("dmp", "cubeless-money", "cubeful-money"):
            raise ValueError("Provide --game-mode for a legacy resume without a valid mode")
        # Compare effective values, just as on the original fresh run.
        apply_cubeful_money_upgrades(args)
    for flag in explicit & {"activation", "raw_logits", "output_mode", "encoder"}:
        key = "encoder_name" if flag == "encoder" else flag
        if key in meta and getattr(args, flag) != meta[key]:
            raise ValueError(f"--{flag.replace('_', '-')} conflicts with the saved model")
    if any(type(getattr(args, k)) is not int or getattr(args, k) <= 0
           for k in ("batch_size", "epochs_per_round")):
        raise ValueError("Invalid resume batch size or epochs per round")
    for value in ([args.lr] if args.end_lr is None else [args.lr, args.end_lr]):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("Invalid resume learning rate")
    td_progress(state, args.num_episodes, args.episodes_per_round)
    return state


def load_td_checkpoint(args, explicit, tool, net, save_path, state, source):
    """Resolve directory-style saves after architecture selection."""
    sidecar = resume_sidecar_path(save_path) if save_path else None
    if state is None and args.auto_resume and sidecar and os.path.isfile(sidecar):
        source = sidecar
        state = restore_td_args(args, explicit, tool, source)
    if state is not None:
        validate_resume_model_meta(net, state, source)
        validate_td_optimizer(net, state)
        net.load_state_dict(state["model_state_dict"])
        if not save_path:
            save_path = (state.get("paths") or {}).get("save_path")
            sidecar = resume_sidecar_path(save_path) if save_path else source
        if sidecar and os.path.exists(sidecar) and not os.path.samefile(sidecar, source):
            raise ValueError(f"Destination already has a different recovery file: {sidecar}")
        sched = state["schedule"]
        print(f"Resumed from sidecar {source}: "
              f"episodes={sched['episodes_done']}/{args.num_episodes}, "
              f"round={sched['round_idx']}, opt_step={state['optimizer_state'].get('step', 0)}",
              flush=True)
    return save_path, sidecar, state, source


def validate_td_optimizer(net, state):
    """Both the MLX and Torch loaders otherwise skip incompatible tensors."""
    opt = state["optimizer_state"]
    entries = opt.get("params") or []
    params = list(net.parameters())
    if len(entries) != len(params):
        raise ValueError("Resume optimizer parameter count does not match model")
    step = opt.get("step", 0)
    if type(step) is not int or step < 0:
        raise ValueError("Invalid optimizer step")
    adam = opt["type"] == "adam"
    for entry, param in zip(entries, params):
        if not isinstance(entry, dict):
            raise ValueError("Invalid resume optimizer parameter state")
        if adam and entry.get("step", step) != step:
            raise ValueError("Inconsistent Adam step in resume state")
        for key in (("m", "v") if adam else ("v",)):
            tensor = entry.get(key)
            if tensor is None and (not adam or step == 0):
                continue
            if getattr(tensor, "shape", None) != param.shape:
                raise ValueError(f"Invalid resume optimizer tensor {key}, expected {param.shape}")
