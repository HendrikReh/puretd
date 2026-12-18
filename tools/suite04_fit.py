"""Train the three fixed Contact 04 objectives and verify the fourth-epoch freeze."""

import argparse
import json
import math

import numpy as np
import suite02 as protocol
import suite02_fit as shared
import suite02_labels as teacher
import suite02_play as play
import suite03_fit as checks
import suite04 as driver
import suite04_review as review
import suite_contact as study
import suite_eval_stats as stats
import suite_fit_data as data
import suite_labels as labels

RUN = driver.RUN
FIT = driver.FIT
ARMS = tuple(FIT["arms"])
MODELS = ("parent", *ARMS)
CONTRASTS = (("guarded", "softened"), ("guarded", "broad"), ("softened", "broad"))
RECEIPT_SHA = "ad54d54f1cd7f2716fc904fbe9121350a40ac078aa137af618c08dec8680de70"


def inputs():
    """Reproduce the published review separately from the optimizer."""
    protocol.inputs()
    evidence = study.load(study.SUITE / "suite-contact-results-04.json", RECEIPT_SHA)
    if review.audit() != evidence or not evidence["review"]["results"]["advance"]:
        raise ValueError("Contact 04 needs a verified passing review")
    return evidence


def training(path, dest, info):
    """Align the frozen three-arm view with development labels only."""
    saved = study.load(dest / "manifest.json", info["manifest_sha256"])
    if (
        {**saved, "manifest_sha256": info["manifest_sha256"]} != info
        or saved["arms"] != list(ARMS)
        or saved["shuffle_sha256"] != FIT["shuffle_sha256"]
        or saved["rank_weight"] != 1
        or saved["protocol_sha256"] != RUN.sha
    ):
        raise ValueError("Incompatible training manifest")
    payload = study.checked(dest / "targets.npz", saved["targets_sha256"])
    if any(p.stat().st_mode & 0o222 for p in (dest / "manifest.json", payload)):
        raise ValueError("Training files are writable")
    with np.load(payload, allow_pickle=False) as archive:
        if set(archive.files) != {"identity", "indices", "mask", "parent", "targets"}:
            raise ValueError("Unexpected optimizer input")
        ids, indices, mask, parents, targets = (
            archive[k] for k in ("identity", "indices", "mask", "parent", "targets")
        )
    n = saved["rows"]
    if (
        targets.shape != (n, len(ARMS), study.FIT["shortlist"])
        or mask.shape != (n, study.FIT["shortlist"])
        or mask.sum() != saved["plays"]
        or not np.array_equal(mask, indices >= 0)
    ):
        raise ValueError("Wrong number of rows or shortlisted plays")
    records = []
    weights = dict.fromkeys(ARMS, 1.0)
    source = data.rows(study.checked(path, saved["train_sha256"]))
    for i, row in zip(range(n), source, strict=True):
        record = labels.shortlist(row, weights)
        if (
            [row["game"], row["turn"]] != ids[i].tolist()
            or record["indices"] != indices[i, mask[i]].tolist()
            or record["parent"] != parents[i]
            or mask[i].tolist()
            != [j < len(record["indices"]) for j in range(len(mask[i]))]
        ):
            raise ValueError("Training identity, parent or candidate order mismatch")
        records.append(record)
    targets.flags.writeable = False
    return records, {arm: targets[:, j, :] for j, arm in enumerate(ARMS)}


def validation(records, picks):
    """Bootstrap the same validation games for all models and all six contrasts."""
    part = driver.PART["validation"]
    games = part["games"]
    if (
        len(records) != part["decisions"]
        or set(picks) != set(MODELS)
        or any(len(indices) != len(records) for indices in picks.values())
    ):
        raise ValueError("Incomplete validation")
    totals = np.zeros((games, 1 + len(MODELS)))
    for i, row in enumerate(records):
        g = row["game"] - part["first"]
        eq = row["eq"]
        if (
            g not in range(games)
            or row["seed"] != RUN.seed_base + row["game"]
            or row["parent"] != picks["parent"][i]
            or any(picks[m][i] not in range(len(eq)) for m in MODELS)
        ):
            raise ValueError("Invalid validation source or pick")
        best = max(eq)
        totals[g] += [1, *(500 * (best - eq[picks[m][i]]) for m in MODELS)]

    def ratios(sums):
        if (sums[:, 0] == 0).any():
            raise ValueError("Empty validation sample")
        return sums[:, 1:] / sums[:, :1]

    point = ratios(totals.sum(axis=0, keepdims=True))[0]
    rng = np.random.Generator(np.random.PCG64(stats.BOOT_SEED))
    draws = np.empty((stats.BOOTSTRAPS, len(MODELS)))
    for start in range(0, len(draws), 128):
        chunk = draws[start : start + 128]
        sample = rng.integers(games, size=(len(chunk), games))
        chunk[:] = ratios(totals[sample].sum(axis=1))

    def estimate(value, draws):
        return {"pr": float(value), "ci95": np.percentile(draws, [2.5, 97.5]).tolist()}

    result = {
        "decisions": len(records),
        "games_with_decisions": int(np.count_nonzero(totals[:, 0])),
        **{m: estimate(point[k], draws[:, k]) for k, m in enumerate(MODELS)},
    }
    for a, b in (*CONTRASTS, *((a, "parent") for a in ARMS)):
        i, j = MODELS.index(a), MODELS.index(b)
        result[f"{a}-{b}"] = {
            **estimate(point[i] - point[j], draws[:, i] - draws[:, j]),
            "disagreements": sum(
                x != y for x, y in zip(picks[a], picks[b], strict=True)
            ),
        }
    return {"all": result}


def check_budget(curve, result, counts):
    checks.check_curve(curve, result["selected"], RUN)
    for arm in ARMS:
        elapsed = result["active_seconds"][arm]
        rows = [r for r in curve if r["arm"] == arm]
        if (
            not 0 < elapsed <= 60 * driver.LIMIT["fit_minutes_per_arm"]
            or sum(r["visits"] for r in rows) != FIT["visits_per_arm"]
            or sum(r["updates"] for r in rows) != FIT["updates_per_arm"]
            or any(
                r["decisions"] != counts["validation"]
                or r["plays"] != counts["validation_plays"]
                for r in rows
            )
        ):
            raise ValueError("Unmatched fit budget or coverage")


def fit(out, deadline, details):
    folder, graded = teacher.completed(RUN)
    reviews, passed = protocol.previous("review", RUN)
    if (
        passed["training"] != details["training"]
        or graded["files"] != details["labels"]
    ):
        raise ValueError("Inputs changed after reservation")
    records, targets = training(
        folder / "train.jsonl", reviews / "training", details["training"]
    )
    result = shared.fit_arms(
        out,
        deadline,
        RUN,
        folder,
        graded,
        reviews,
        records,
        {"rank_weight": FIT["rank_weight"]},
        targets=targets,
    )
    spec = study.load(out / "freeze.json", result["freeze_sha256"])
    curve = study.load(out / "curve.json", spec["curve_sha256"])
    check_budget(curve, result, graded["counts"])
    estimates = checks.verify_exports(
        out, spec, deadline, experiment=RUN, estimate=validation
    )
    if (
        inputs()["review"]["report_sha256"] != spec["review_sha256"]
        or checks.environment() != details["environment"]
    ):
        raise ValueError("Fit inputs changed")
    spec.update(
        protocol=RUN.name,
        review_receipt_sha256=RECEIPT_SHA,
        fit_plan_sha256=study.digest(out / "plan.json"),
        routing=protocol.PIN["routing"],
        training=details["training"],
        validation={
            "bootstrap_seed": stats.BOOT_SEED,
            "game_bootstraps": stats.BOOTSTRAPS,
            "paired_pr": estimates,
        },
        comparison=details["comparison"],
    )
    play.check_freeze(out, spec, result, RUN)
    labels.write_json(out / "freeze.json", spec)
    for path in [
        out / "freeze.json",
        out / "curve.json",
        out / "validation-picks.json",
        *(out / "models").iterdir(),
        *(out / arm / name for arm in ARMS for name in ("selected.pt", "selected.bin")),
    ]:
        path.chmod(0o400)
    result["freeze_sha256"] = study.digest(out / "freeze.json")
    print("Verified fourth-epoch freeze", result["freeze_sha256"], flush=True)
    return result


def launch():
    evidence = inputs()
    details = {
        "action": "Fit Broad, Softened and Guarded sequentially from the same parent with fresh MLX Adam state. Freeze only epoch four and independently verify all exports. No games or sealed grading.",
        "environment": checks.environment(),
        "review_receipt_sha256": RECEIPT_SHA,
        "review": evidence["review"]["report_sha256"],
        "bank": evidence["splits"]["results"]["manifest_sha256"],
        "labels": evidence["labels"]["results"]["files"],
        "training": evidence["review"]["results"]["training"],
        "comparison": play.comparison(RUN),
        "validation": {
            "teacher": "GNUbg native 2-ply",
            "game_bootstraps": stats.BOOTSTRAPS,
            "bootstrap_seed": stats.BOOT_SEED,
        },
    }
    protocol.run(
        "fit",
        len(ARMS) * driver.LIMIT["fit_minutes_per_arm"],
        details,
        lambda out, deadline: fit(out, deadline, details),
        experiment=RUN,
    )


def audit():
    evidence = inputs()
    out, spec, digest = play.frozen(RUN)
    _, result = protocol.previous("fit", RUN)
    plan = study.load(out / "plan.json", spec["fit_plan_sha256"])
    curve = study.load(out / "curve.json", spec["curve_sha256"])
    check_budget(curve, result, evidence["labels"]["results"]["counts"])
    if (
        plan["phase"]["comparison"] != spec["comparison"]
        or plan["phase"]["training"] != spec["training"]
        or plan["phase"]["review_receipt_sha256"] != RECEIPT_SHA
        or spec["review_receipt_sha256"] != RECEIPT_SHA
        or spec["review_sha256"] != evidence["review"]["report_sha256"]
        or any(
            path.stat().st_mode & 0o222
            for path in [out / "freeze.json", *(out / "models").iterdir()]
        )
    ):
        raise ValueError("Unverified comparison inputs")
    picks = study.load(out / "validation-picks.json", spec["picks_sha256"])
    folder, _ = teacher.completed(RUN)
    records = list(data.rows(folder / "valid.jsonl"))
    if validation(records, picks) != spec["validation"]["paired_pr"]:
        raise ValueError("Changed validation results")
    for arm in ARMS:
        entry = spec["arms"][arm]
        changes = shared.changes(records, picks[arm])
        gross = changes["all"]
        if changes != entry["changes"] or not math.isclose(
            spec["baseline"]["pr"] - entry["pr"],
            gross["gains_pr"] + gross["regressions_pr"],
            abs_tol=1e-10,
        ):
            raise ValueError("Unreconciled validation changes")
    return {
        "run": out.name,
        "freeze_sha256": digest,
        "report_sha256": study.digest(out / "report.json"),
        "fit_revision": plan["revision"],
        "active_seconds": result["active_seconds"],
        "curve": curve,
        "freeze": spec,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "audit"))
    args = parser.parse_args()
    if args.action == "fit":
        launch()
    else:
        print(json.dumps(audit(), sort_keys=True, indent=2, allow_nan=False))
