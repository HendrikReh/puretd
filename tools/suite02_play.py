"""Direct development screen on common dice, independent of teacher validation PR."""

import argparse
import hashlib
import subprocess
import sys

import suite02 as protocol
import suite02_labels as teacher
import suite_contact as study
import suite_eval_stats as stats
import suite_evaluate as evaluation
import suite_labels as labels

ARMS = protocol.PLAN["fit"]["arms"]


def check_freeze(folder, spec, result, experiment):
    _, manifest = teacher.development(experiment)
    arms = experiment.plan["fit"]["arms"]
    expected_models = {
        "parent.bin",
        "parent.pt",
        "reference.pt",
        *(a + s for a in arms for s in (".pt", ".bin")),
    }
    if set(spec["models"]) != expected_models or set(spec["arms"]) != set(arms):
        raise ValueError("Missing or unexpected frozen models")
    if experiment != protocol.CONTACT02:
        _, receipt = protocol.previous("review", experiment)
        if experiment.name == "suite-contact-04":
            if not receipt["advance"] or spec["training"] != receipt["training"]:
                raise ValueError("Different training targets")
            weights = {"rank_weight": receipt["training"]["rank_weight"]}
        else:
            weights = receipt["targeted"]
        if (
            spec["comparison"] != comparison(experiment)
            or spec["protocol"] != experiment.name
            or spec["weights"] != weights
            or spec["labels"] != receipt["labels"]
            or spec["routing"] != protocol.PIN["routing"]
        ):
            raise ValueError("Different review or comparison settings")
    if (
        spec["protocol_sha256"] != experiment.sha
        or spec["recipe"] != experiment.plan["fit"]
        or spec["teacher"] != study.PLAN["teacher"]
        or spec["baseline"] != result["baseline"]
        or spec["split"] != manifest
        or spec["games"] != experiment.plan["paired_games"]
        or spec["artifacts"] != protocol.FROZEN["artifacts"]
        or spec["arms"] != result["selected"]
        or spec["referees"] != experiment.plan["checker"]
    ):
        raise ValueError("Frozen experiment changed")
    for name, digest in spec["models"].items():
        study.checked(folder / "models" / name, digest)
    for arm in arms:
        selected = spec["arms"][arm]
        if (
            selected["epoch"] != experiment.plan["fit"]["selected_epoch"]
            or selected["seed"] != experiment.plan["fit"]["order_seed"]
            or selected["protocol"] != experiment.name
            or selected["arm"] != arm
            or selected["export_sha256"] != spec["models"][arm + ".bin"]
            or selected["checkpoint_sha256"] != spec["models"][arm + ".pt"]
        ):
            raise ValueError("Wrong selection")
    for name in ("parent.pt", "parent.bin", "reference.pt"):
        if spec["models"][name] != protocol.PIN[name.replace(".", "_")]:
            raise ValueError("Wrong reference or parent")


def frozen(experiment=protocol.CONTACT02):
    folder, result = protocol.previous("fit", experiment)
    spec = study.load(folder / "freeze.json", result["freeze_sha256"])
    check_freeze(folder, spec, result, experiment)
    return folder, spec, result["freeze_sha256"]


def settings(stage, experiment=protocol.CONTACT02):
    config = experiment.plan["paired_games"]
    opts = {**evaluation.GAMES, **config[stage]}
    if (
        opts["pairs"] != 5000
        or config["cube"]
        or config["bearoff"]
        or config["minimum_mean_mEq"] != 1.5
        or config["maximum_absolute_luck_z_exclusive"] != 3
        or any(
            opts[k] != config[k]
            for k in ("backend", "plies", "opening_correction", "every", "beta")
        )
    ):
        raise ValueError("Unsupported paired game settings")
    return opts


def comparison(experiment):
    """Fingerprint the actual pair streams without rolling dice or playing games."""
    stages = {}
    streams = set()
    for stage in ("development", "tier1"):
        opts = settings(stage, experiment)
        seeds = [
            hashlib.sha256(
                f"{opts['seed_namespace']}:{opts['seed']}:{i}".encode("ascii")
            ).digest()[:8]
            for i in range(opts["pairs"])
        ]
        if len(set(seeds)) != len(seeds) or not streams.isdisjoint(seeds):
            raise ValueError("Repeated dice stream")
        streams.update(seeds)
        stages[stage] = {
            "strength": opts,
            "pair_seeds_sha256": hashlib.sha256(b"".join(seeds)).hexdigest(),
        }
    if experiment.name == "suite-contact-04":
        config = experiment.plan["paired_games"]
        return {
            "stages": stages,
            "arms": experiment.plan["fit"]["arms"],
            "primary": config["primary"],
            "secondary": config["secondary"],
            "units": "Raw and adjusted mEq/game. Paired 95% normal intervals over swapped-seat pair means.",
            "gate": config["gate"],
            "guardrails": config["guardrails"],
        }
    return {
        "stages": stages,
        "primary": "targeted minus broad against the same parent",
        "units": "Raw and luck-adjusted mEq/game. Paired 95% normal intervals over swapped-seat pair means.",
        "gate": "Complete healthy arms. Require adjusted mean >= 1.5, upper 95% bound > 0 and absolute luck z < 3. Require a second receipt before Tier 1.",
        "targeting": "Targeted must pass both screens with positive fresh targeted-minus-broad lower bound.",
    }


def arguments(models, out, arm, stage, experiment=protocol.CONTACT02):
    options = settings(stage, experiment)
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


def audit(out, arm, spec, stage, experiment=protocol.CONTACT02):
    return evaluation.audit_pairs(
        arm, out, {**spec, "strength": settings(stage, experiment)}
    )


def eligible(results):
    if set(results) != set(ARMS) or not all(v["healthy"] for v in results.values()):
        raise ValueError("Both healthy, complete arms are required")
    return [arm for arm in ARMS if results[arm]["tier1"]]


def qualification(folder, receipt, digest, spec):
    if receipt["freeze_sha256"] != digest or not receipt["passers"]:
        raise ValueError("Keep the independent tests sealed")
    gate = study.load(folder / "qualification.json", receipt["qualification_sha256"])
    if (
        gate["freeze_sha256"] != digest
        or gate["passers"] != receipt["passers"]
        or gate["models"] != spec["models"]
        or gate["comparison"] != spec["comparison"]
        or gate["targeted"] != receipt["scores"]["pairs_sha256"]
    ):
        raise ValueError("Qualification receipt mismatch")
    return gate


def screen(stage, arm, retry=0, *, experiment=protocol.CONTACT02):
    if stage not in ("development", "tier1") or arm not in ARMS:
        raise ValueError("Unknown game stage or arm")
    protocol.inputs()
    folder, spec, digest = frozen(experiment)
    if stage == "tier1":
        dev_folder, dev = protocol.previous("development-targeted", experiment)
        if dev["freeze_sha256"] != digest or not dev["passers"]:
            raise ValueError("Keep the independent tests sealed")
        if experiment != protocol.CONTACT02:
            qualification(dev_folder, dev, digest, spec)
    if arm == "targeted":
        first, receipt = protocol.previous(stage + "-broad", experiment)
        broad, other = audit(first, "broad", spec, stage, experiment)
        if receipt["freeze_sha256"] != digest or receipt["scores"] != broad:
            raise ValueError("Different broad comparison")

    def execute(out, deadline):
        with (out / "games.log").open("x") as stream:
            subprocess.run(
                arguments(folder / "models", out, arm, stage, experiment),
                cwd=protocol.ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=protocol.remaining(deadline),
            )
        scores, values = audit(out, arm, spec, stage, experiment)
        if frozen(experiment)[2] != digest or not scores["healthy"]:
            raise ValueError("Invalid luck or changed freeze")
        report = {"scores": scores, "freeze_sha256": digest}
        if arm == "targeted":
            report["targeted_minus_broad"] = stats.strength(values - other)
            passes = eligible({"broad": broad, "targeted": scores})
            if stage == "tier1":
                passes = [a for a in passes if a in dev["passers"]]
                report["targeting_advantage"] = (
                    "targeted" in passes
                    and report["targeted_minus_broad"]["ci95_mEq"][0] > 0
                )
            elif passes and experiment != protocol.CONTACT02:
                gate = {
                    "freeze_sha256": digest,
                    "models": spec["models"],
                    "comparison": spec["comparison"],
                    "broad": broad["pairs_sha256"],
                    "targeted": scores["pairs_sha256"],
                    "passers": passes,
                }
                labels.write_json(out / "qualification.json", gate)
                report["qualification_sha256"] = study.digest(
                    out / "qualification.json"
                )
            report.update(passers=passes, advance=bool(passes))
        return report

    details = {
        "action": f"{stage} {arm} vs parent, both seats. Run both arms to complete paired comparison. No promotion or test access.",
        "strength": settings(stage, experiment),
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
        experiment=experiment,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["development", "tier1"])
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--retry", type=int, default=0)
    args = parser.parse_args()
    screen(args.stage, args.arm, args.retry)
