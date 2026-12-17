"""Direct development screen on common dice, independent of teacher validation PR."""

import argparse
import subprocess
import sys

import suite02 as protocol
import suite02_labels as teacher
import suite_contact as study
import suite_eval_stats as stats
import suite_evaluate as evaluation

ARMS = protocol.PLAN["fit"]["arms"]


def frozen():
    folder, result = protocol.previous("fit")
    spec = study.load(folder / "freeze.json", result["freeze_sha256"])
    _, manifest = teacher.development()
    if (
        spec["protocol_sha256"] != protocol.PLAN_SHA
        or spec["split"] != manifest
        or spec["games"] != protocol.PLAN["paired_games"]
        or spec["artifacts"] != protocol.FROZEN["artifacts"]
        or spec["arms"] != result["selected"]
        or spec["referees"] != protocol.PLAN["checker"]
    ):
        raise ValueError("Frozen experiment changed")
    for name, digest in spec["models"].items():
        study.checked(folder / "models" / name, digest)
    for arm in ARMS:
        selected = spec["arms"][arm]
        if (
            selected["epoch"] != protocol.PLAN["fit"]["selected_epoch"]
            or selected["export_sha256"] != spec["models"][arm + ".bin"]
            or selected["checkpoint_sha256"] != spec["models"][arm + ".pt"]
        ):
            raise ValueError("Wrong selection")
    for name in ("parent.pt", "parent.bin", "reference.pt"):
        if spec["models"][name] != protocol.PIN[name.replace(".", "_")]:
            raise ValueError("Wrong reference or parent")
    return folder, spec, result["freeze_sha256"]


def settings(stage):
    config = protocol.PLAN["paired_games"]
    return {**evaluation.GAMES, **config[stage]}


def arguments(models, out, arm, stage):
    options = settings(stage)
    return [
        sys.executable,
        "-B",
        str(protocol.ROOT / evaluation.VR),
        "--backend",
        options["backend"],
        "--game-mode",
        "cubeless-money",
        "--side1",
        str(models / (arm + ".pt")),
        "--side2",
        str(models / "parent.pt"),
        "--reference",
        str(models / "reference.pt"),
        "--single-pass",
        "--pairs",
        str(options["pairs"]),
        "--workers",
        str(options["workers"]),
        "--chunk-pairs",
        str(options["chunk_pairs"]),
        "--seed",
        str(options["seed"]),
        "--out",
        str(out / "pairs.npz"),
    ]


def audit(out, arm, spec, stage):
    return evaluation.audit_pairs(arm, out, {**spec, "strength": settings(stage)})


def eligible(results):
    if set(results) != set(ARMS) or not all(v["healthy"] for v in results.values()):
        raise ValueError("Both healthy, complete arms are required")
    return [arm for arm in ARMS if results[arm]["tier1"]]


def screen(stage, arm, retry=0):
    protocol.inputs()
    folder, spec, digest = frozen()
    if stage == "tier1":
        _, dev = protocol.previous("development-targeted")
        if dev["freeze_sha256"] != digest or not dev["passers"]:
            raise ValueError("Keep the independent tests sealed")
    if arm == "targeted":
        first, receipt = protocol.previous(stage + "-broad")
        broad, other = audit(first, "broad", spec, stage)
        if receipt["freeze_sha256"] != digest or receipt["scores"] != broad:
            raise ValueError("Different broad comparison")

    def execute(out, deadline):
        with (out / "games.log").open("x") as stream:
            subprocess.run(
                arguments(folder / "models", out, arm, stage),
                cwd=protocol.ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=protocol.remaining(deadline),
            )
        scores, values = audit(out, arm, spec, stage)
        if frozen()[2] != digest or not scores["healthy"]:
            raise ValueError("Invalid luck or changed freeze")
        report = {"scores": scores, "freeze_sha256": digest}
        if arm == "targeted":
            report["targeted_minus_broad"] = stats.strength(values - other)
            passes = eligible({"broad": broad, "targeted": scores})
            if stage == "tier1":
                passes = [a for a in passes if a in dev["passers"]]
            report.update(passers=passes, advance=bool(passes))
        return report

    details = {
        "action": f"{stage} {arm} vs parent, both seats. Run both arms to complete paired comparison. No promotion or test access.",
        "strength": settings(stage),
        "freeze_sha256": digest,
        "models": spec["models"],
        "units": "Candidate mEq/game. Raw and adjusted, 95% normal intervals over independent pair means.",
        "gate": "Require healthy games. Finish the paired screen before applying the +1.5 threshold. Keep development and Tier 1 separate.",
    }
    protocol.run(
        stage + "-" + arm,
        protocol.LIMIT["game_minutes_per_arm_per_stage"],
        details,
        execute,
        retry,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["development", "tier1"])
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--retry", type=int, default=0)
    args = parser.parse_args()
    screen(args.stage, args.arm, args.retry)
