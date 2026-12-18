"""Audit Contact 04 game receipts and independently reconstruct all paired estimates."""

import argparse
import json
import math
import statistics

import numpy as np
import suite04_play as games
import suite_contact as study

RUN = games.RUN
FIT_SHA = "3de3a8b398bc899ee7e2561b9dbf6cbb637d16927e9adfb25e39fcf3f94797aa"


def check_estimate(values, expected):
    """Check the NumPy summaries using scalar pair means in game points."""
    mean = 1000 * statistics.fmean(values)
    se = 1000 * statistics.stdev(values) / math.sqrt(len(values))
    np.testing.assert_allclose(
        [mean, se, mean - 1.96 * se, mean + 1.96 * se],
        [expected["mean_mEq"], expected["se_mEq"], *expected["ci95_mEq"]],
        atol=1e-10,
        rtol=0,
    )


def reconstruct(archive, scores):
    """Average opposite seats after subtracting luck from each signed result."""
    n = scores["pairs"]
    if n != 5000 or archive["pair_id"].tolist() != list(range(n)):
        raise ValueError("Missing or reordered pairs")
    raw, luck = archive["raw"], archive["luck"]
    if raw.shape != (n, 2) or luck.shape != raw.shape or not np.isfinite(luck).all():
        raise ValueError("Incomplete paired outcomes")
    paired = {"raw": [], "adjusted": []}
    correction = []
    for (a, b), (x, y) in zip(raw.tolist(), luck.tolist(), strict=True):
        paired["raw"].append((a + b) / 2)
        paired["adjusted"].append(((a - x) + (b - y)) / 2)
        correction.append((x + y) / 2)
    for mode, values in paired.items():
        check_estimate(values, scores[mode])
    z = statistics.fmean(correction) * math.sqrt(n) / statistics.stdev(correction)
    if not math.isclose(z, scores["luck_z"], abs_tol=1e-10, rel_tol=0) or abs(z) >= 3:
        raise ValueError("Invalid luck diagnostics")
    return paired


def receipt(stage, arm, spec, digest, entries, previous):
    run = RUN.run_id(stage + "-" + arm)
    record = entries[run]
    out = games.protocol.LOG / run
    plan = study.load(out / "plan.json", record["plan_sha256"])
    report = study.load(out / "report.json", record["report_sha256"])
    result = report["results"]
    details = plan["phase"]
    if (
        record["owner"] != RUN.owner
        or not record["finished_utc"]
        or plan["owner"] != RUN.owner
        or plan["run_id"] != run
        or plan["protocol_sha256"] != RUN.sha
        or plan["protocol"] != RUN.plan
        or plan["inputs"] != RUN.plan["pinned_inputs"]
        or plan["minutes"] != RUN.plan["limits"]["game_minutes_per_arm_per_stage"]
        or not 0 < report["seconds"] <= plan["minutes"] * 60
        or report["plan_sha256"] != record["plan_sha256"]
        or report["decision"] != record["decision"]
        or report["decision"] != ("continue" if result.get("advance", True) else "stop")
        or result["freeze_sha256"] != digest
        or details["freeze_sha256"] != digest
        or details["models"] != spec["models"]
        or details["comparison"] != spec["comparison"]
        or details["strength"] != spec["comparison"]["stages"][stage]["strength"]
        or details["development_passers"] != previous
    ):
        raise ValueError("Wrong run receipt or comparison settings")
    scores, _ = games.read_scores(out, arm, spec, stage)
    if scores != result["scores"]:
        raise ValueError("Changed game scores")
    with np.load(
        study.checked(out / "pairs.npz", scores["pairs_sha256"]), allow_pickle=False
    ) as archive:
        meta = json.loads(str(archive["metadata"]))
        if (
            meta["git_commit"] != plan["revision"]
            or meta["play_path"] != "native-c-single-pass"
        ):
            raise ValueError("Unexpected game runner")
        paired = reconstruct(archive, scores)
        totals = {k: int(archive[k].sum()) for k in ("turns", "corrected")}
    return (
        {
            "run": run,
            "revision": plan["revision"],
            "decision": report["decision"],
            "plan_sha256": record["plan_sha256"],
            "report_sha256": record["report_sha256"],
            "seconds": report["seconds"],
            "scores": scores,
            "games": 2 * scores["pairs"],
            **totals,
        },
        paired,
        result,
    )


def audit(stage):
    _, spec, digest = games.play.frozen(RUN)
    fit = study.load(study.SUITE / "suite-contact-fit-04.json", FIT_SHA)
    if fit["freeze_sha256"] != digest or fit["freeze"] != spec:
        raise ValueError("Different fourth-epoch freeze")
    previous = games.qualified(spec, digest) if stage == "tier1" else None
    entries = {row["run_id"]: row for row in games.protocol.queue.status()["history"]}
    arms, pairs, passers = {}, {}, []
    for arm in games.ARMS:
        info, pairs[arm], result = receipt(stage, arm, spec, digest, entries, previous)
        arms[arm] = info
        adjusted = info["scores"]["adjusted"]
        passed = adjusted["mean_mEq"] >= 1.5 and adjusted["ci95_mEq"][1] > 0
        if passed != info["scores"]["tier1"]:
            raise ValueError("Wrong arm decision")
        if passed and (previous is None or arm in previous):
            passers.append(arm)
    if result["passers"] != passers or result["advance"] != bool(passers):
        raise ValueError("Wrong stage decision")
    contrasts = result["contrasts"]
    for a, b in games.fit.CONTRASTS:
        for mode in ("raw", "adjusted"):
            differences = [
                x - y for x, y in zip(pairs[a][mode], pairs[b][mode], strict=True)
            ]
            check_estimate(differences, contrasts[f"{a}_minus_{b}"][mode])
    final = games.protocol.LOG / arms["guarded"]["run"]
    extra = {}
    if stage == "tier1":
        lower = contrasts["guarded_minus_softened"]["adjusted"]["ci95_mEq"][0]
        if result["guard_advantage"] != ("guarded" in passers and lower > 0):
            raise ValueError("Wrong independent contrast decision")
        extra = {
            "guard_advantage": result["guard_advantage"],
            "development_passers": previous,
        }
    elif passers:
        if games.qualified(spec, digest) != passers:
            raise ValueError("Wrong second receipt")
        extra["qualification_sha256"] = result["qualification_sha256"]
    elif "qualification_sha256" in result or (final / "qualification.json").exists():
        raise ValueError("Unexpected qualification after development stop")
    return {
        "stage": stage,
        "owner": RUN.owner,
        "freeze_sha256": digest,
        **spec["comparison"]["stages"][stage],
        "arms": arms,
        "contrasts": contrasts,
        "passers": passers,
        "decision": arms["guarded"]["decision"],
        **extra,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "tier1"))
    print(
        json.dumps(
            audit(parser.parse_args().stage), sort_keys=True, indent=2, allow_nan=False
        )
    )
