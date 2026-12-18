"""Preflight Contact 04. Only explicit stage commands can reserve a game arm."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import suite02 as protocol
import suite02_play as play
import suite04_fit as fit
import suite_contact as study
import suite_eval_stats as stats
import suite_labels as labels

RUN, ARMS = fit.RUN, fit.ARMS


def prepare():
    """Load each checkpoint via the real variance exporter, without starting workers."""
    receipt = fit.audit()
    spec = receipt["freeze"]
    models = protocol.LOG / receipt["run"] / "models"
    os.environ.update(protocol.ENV)
    sys.path.insert(0, str(protocol.ROOT))
    try:
        from c_api.puretd_py import KIND_PROB5, Engine
        from experiments.head_to_head import variance
    finally:
        sys.path.pop(0)
    for name in (*fit.MODELS, "reference"):
        binary = Path(variance._export_bin_fast(str(models / (name + ".pt"))))
        expected = (
            study.digest(protocol.REF)
            if name == "reference"
            else spec["models"][name + ".bin"]
        )
        study.checked(binary, expected)
        engine = Engine(str(binary), backend="neon", bearoff=False)
        try:
            if engine.kind != KIND_PROB5:
                raise ValueError("Unexpected player or reference model")
        finally:
            engine.close()

    plan = {}
    for stage, details in spec["comparison"]["stages"].items():
        opts = details["strength"]
        seeds = (variance.pair_seed(opts["seed"], i) for i in range(opts["pairs"]))
        digest = hashlib.sha256(
            b"".join(s.to_bytes(8, "little") for s in seeds)
        ).hexdigest()
        if digest != details["pair_seeds_sha256"]:
            raise ValueError("Wrong variance runner streams")
        plan[stage] = {}
        for arm in ARMS:
            run = RUN.run_id(stage + "-" + arm)
            args = play.arguments(models, protocol.LOG / run, arm, stage, RUN)
            plan[stage][arm] = {"run": run, "args": args}
    return {"freeze_sha256": receipt["freeze_sha256"], "plan": plan}


def read_scores(folder, arm, spec, stage):
    scores, adjusted = play.audit(folder, arm, spec, stage, RUN)
    if not scores["healthy"]:
        raise ValueError("Invalid luck diagnostics")
    with np.load(
        study.checked(folder / "pairs.npz", scores["pairs_sha256"]), allow_pickle=False
    ) as archive:
        raw = archive["raw"].mean(axis=1)
    return scores, {"raw": raw, "adjusted": adjusted}


def summarize(scores, observations, previous=None):
    if set(scores) != set(ARMS) or not all(v["healthy"] for v in scores.values()):
        raise ValueError("Require three complete healthy comparisons")
    contrasts = {
        a + "_minus_" + b: {
            mode: stats.strength(observations[a][mode] - observations[b][mode])
            for mode in ("raw", "adjusted")
        }
        for a, b in fit.CONTRASTS
    }
    passers = [
        arm
        for arm in ARMS
        if scores[arm]["tier1"] and (previous is None or arm in previous)
    ]
    report = {"passers": passers, "contrasts": contrasts, "advance": bool(passers)}
    if previous is not None:
        lower = contrasts["guarded_minus_softened"]["adjusted"]["ci95_mEq"][0]
        report["guard_advantage"] = "guarded" in passers and lower > 0
    return report


def earlier(stage, arms, spec, digest):
    scores, observations = {}, {}
    for arm in arms:
        folder, record = protocol.previous(stage + "-" + arm, RUN)
        scores[arm], observations[arm] = read_scores(folder, arm, spec, stage)
        if record["freeze_sha256"] != digest or record["scores"] != scores[arm]:
            raise ValueError("Previous arm differs from frozen comparison")
    return scores, observations


def gate(spec, digest, scores):
    return {
        "freeze_sha256": digest,
        "models": spec["models"],
        "comparison": spec["comparison"],
        "pairs": {arm: scores[arm]["pairs_sha256"] for arm in ARMS},
        "passers": [arm for arm in ARMS if scores[arm]["tier1"]],
    }


def qualified(spec, digest):
    """Require the all-arm second receipt before any independent games."""
    folder, record = protocol.previous("development-guarded", RUN)
    if record["freeze_sha256"] != digest or not record["passers"]:
        raise ValueError("Independent games remain sealed")
    scores, observations = earlier("development", ARMS, spec, digest)
    expected = gate(spec, digest, scores)
    decision = summarize(scores, observations)
    if (
        study.load(folder / "qualification.json", record["qualification_sha256"])
        != expected
        or any(record[k] != v for k, v in decision.items())
        or not decision["advance"]
    ):
        raise ValueError("Development qualification changed")
    return decision["passers"]


def screen(stage, arm):
    if stage not in ("development", "tier1") or arm not in ARMS:
        raise ValueError("Unknown comparison")
    prepared = prepare()
    _, spec, digest = play.frozen(RUN)
    if digest != prepared["freeze_sha256"]:
        raise ValueError("Models changed after preflight")
    previous = qualified(spec, digest) if stage == "tier1" else None
    scores, observations = earlier(stage, ARMS[: ARMS.index(arm)], spec, digest)
    command = prepared["plan"][stage][arm]

    def execute(out, deadline):
        if out.name != command["run"]:
            raise ValueError("Wrong comparison output")
        with (out / "games.log").open("x") as stream:
            subprocess.run(
                command["args"],
                cwd=protocol.ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=protocol.remaining(deadline),
            )
        scores[arm], observations[arm] = read_scores(out, arm, spec, stage)
        protocol.inputs()
        if play.frozen(RUN)[2] != digest:
            raise ValueError("Changed comparison freeze")
        result = {"scores": scores[arm], "freeze_sha256": digest}
        if arm == ARMS[-1]:
            result.update(summarize(scores, observations, previous))
            if stage == "development" and result["advance"]:
                path = out / "qualification.json"
                labels.write_json(path, gate(spec, digest, scores))
                path.chmod(0o400)
                result["qualification_sha256"] = study.digest(path)
        return result

    details = {
        "action": f"{stage} {arm} vs parent on both seats. Complete all three before deciding.",
        "strength": play.settings(stage, RUN),
        "freeze_sha256": digest,
        "models": spec["models"],
        "comparison": spec["comparison"],
        "development_passers": previous,
    }
    protocol.run(
        stage + "-" + arm,
        fit.driver.LIMIT["game_minutes_per_arm_per_stage"],
        details,
        execute,
        experiment=RUN,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "development", "tier1"))
    parser.add_argument("arm", nargs="?", choices=ARMS)
    args = parser.parse_args()
    if args.stage == "prepare":
        if args.arm:
            parser.error("Preparation checks all three arms")
        print(json.dumps(prepare(), indent=2, allow_nan=False))
    elif not args.arm:
        parser.error("Specify the arm to play")
    else:
        screen(args.stage, args.arm)
