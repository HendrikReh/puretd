"""Re-probe the complete protected catalogue for the new Contact 02 identities."""

import os
import subprocess
import sys
from pathlib import Path

import suite02 as protocol
import suite02_games as games
import suite_contact as study
import suite_splits as split

REPLAY_ROOTS = {
    "replay": "d223e673a71fe396120508b4271a4399a3423b0f4f9ea968776512db039d89bb",
    "continuation": "14e9ba5d032651801bb2d30d13cd395b5cb15276a6737c6e25c52a62846a6c8e",
}


def keys(path):
    if not path.stat().st_size or path.stat().st_size % split.KEY.size:
        raise ValueError(f"Truncated keys in {path.name}")
    with path.open("rb") as stream:
        yield from iter(lambda: stream.read(split.KEY.size), b"")


def additional_inputs(experiment):
    archives = experiment.plan.get("additional_exclusions", {})
    for name, spec in archives.items():
        path = study.checked(protocol.LOG / name, spec["sha256"])
        widths = {
            "queries.bin": split.KEY.size,
            "roots.bin": games.replay.ROOT_ROLL.size,
        }
        if (
            spec["bytes_per_record"] != widths[path.name]
            or path.stat().st_size != widths[path.name] * spec["records"]
        ):
            raise ValueError(f"Incomplete protected archive {name}")
    return archives


def protect_archives(archives, queries, blocked, lab, deadline):
    """Previous raw identities are canonical. Expand recorded dice in the original view."""
    counts = {}
    for name, spec in archives.items():
        source = protocol.LOG / name
        before = len(blocked)
        count = 0

        def rolls(path):
            nonlocal count
            for row in games.historical_rolls(path):
                count += 1
                yield row

        print("Checking archive", name, flush=True)
        if source.name == "queries.bin":
            for value in keys(source):
                count += 1
                if value in queries:
                    blocked.add(value)
        elif source.name == "roots.bin":
            for value in games.identities(lab, rolls(source), deadline):
                if value in queries:
                    blocked.add(value)
        else:
            raise ValueError("Unknown protection format")
        if count != spec["records"]:
            raise ValueError(f"Incomplete expansion of {name}")
        counts[name] = {"records": count, "additional_hits": len(blocked) - before}
        print(name, counts[name], flush=True)
    return counts


def checked_inputs(experiment=protocol.CONTACT02):
    paths, _, _ = protocol.inputs()
    dojo = Path(os.environ["SUITE_DOJO"]).resolve()
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=dojo, text=True
    ).strip()
    if (
        revision != protocol.PIN["routing"]
        or subprocess.run(
            ["git", "status", "--porcelain", "--", "tools/neongammon"],
            cwd=dojo,
            capture_output=True,
            check=True,
        ).stdout
    ):
        raise ValueError("Use the clean pinned NeonDojo helper checkout")
    data = paths["dojo_data"]
    old = data / study.SPLIT["run"]
    previous = study.SPLIT["neondojo"]
    study.checked(old / "audit.json", previous["audit_sha256"])
    history = study.load(old / "history.json", previous["history_sha256"])
    queries = study.load(old / "queries.json", history["queries"])
    if (
        queries["keys"] != previous["query_sha256"]
        or queries["unique"] != previous["distinct_queries"]
    ):
        raise ValueError("Incomplete first bank")
    study.checked(old / "queries.bin", queries["keys"])
    study.checked(old / "proposed.jsonl", queries["raw"])
    study.checked(old / "roots.bin", history["roots"])
    study.checked(old / "suite_contacts", history["binary"])
    study.checked(old / "streams/manifest.json", history["replay"])
    study.checked(
        data / "stage12.6-2026-12-16/screen-500k.jsonl", history["screen_source"]
    )
    live = study.load(
        data / "centered-cube-126-02/frozen/manifest.json", history["live"]
    )
    study.checked(data / "stage12.5-2026-12-16/test/manifest.json", live["earlier"])
    for name, digest in live["previous"].items():
        study.checked(data / "stage12.6-2026-12-16" / name / "results.json", digest)
    for name, digest in REPLAY_ROOTS.items():
        study.checked(protocol.LOG / f"suite-contact-{name}-01/roots.bin", digest)
    assets = data / "neongammon-5.0.0/assets"
    study.checked(
        assets / "verified-manifest",
        "af4cc6d7ebbb41d24f05c2221a4ca6b8df076dbfed6d949f8938f0dab407b547",
    )
    files = {
        str(p.relative_to(assets)): study.digest(p)
        for p in sorted(assets.rglob("*"))
        if p.is_file()
    }
    return {
        "additional_exclusions": additional_inputs(experiment),
        "history": previous["history_sha256"],
        "prior_raw": queries["raw"],
        "prior_keys": queries["keys"],
        "new_archives": REPLAY_ROOTS,
        "assets": files,
        "dojo": str(dojo),
        "data": str(data),
        "lab": str(paths["tools"] / "stage12_lab"),
    }


def intersect(out, sources, queries, deadline, experiment=protocol.CONTACT02):
    data = Path(sources["data"])
    old = data / study.SPLIT["run"]
    history = study.load(old / "history.json", sources["history"])
    # Import from the pinned checkout rather than a mutable installed engine.
    sys.path.insert(0, str(Path(sources["dojo"]) / "tools/neongammon"))
    try:
        from stage12_cube_history import exclusions
    finally:
        sys.path.pop(0)
    prior = exclusions(data / "stage12.5-2026-12-16", data / "stage12.6-2026-12-16")
    if len(prior) != history["inherited"]:
        raise ValueError("Incomplete inherited exclusion chain")
    blocked = queries & prior
    del prior
    counts = {"inherited": len(blocked)}
    count = 0
    for value in keys(old / "queries.bin"):
        if value in queries:
            blocked.add(value)
        count += 1
    if count != study.SPLIT["neondojo"]["distinct_queries"]:
        raise ValueError("Incomplete prior raw exposure")
    counts["contact01_keys"] = count

    def record_rolls():
        for name in REPLAY_ROOTS:
            source = protocol.LOG / f"suite-contact-{name}-01/roots.bin"
            counts[name] = source.stat().st_size // games.replay.ROOT_ROLL.size
            yield from games.historical_rolls(source)

    print("Expanding direct and continuation histories", flush=True)
    for value in games.identities(sources["lab"], record_rolls(), deadline):
        if value in queries:
            blocked.add(value)

    for name, source in (
        ("screen", data / "stage12.6-2026-12-16/screen-500k.jsonl"),
        ("expand", old / "roots.bin"),
    ):
        dest = out / (name + ".hits")
        env = dict(
            os.environ,
            NEONDOJO_NEONGAMMON_ASSETS=str(data / "neongammon-5.0.0/assets"),
            RAYON_NUM_THREADS="6",
        )
        with dest.open("xb") as stream:
            subprocess.run(
                [old / "suite_contacts", name, out / "queries.bin", source],
                check=True,
                stdout=stream,
                timeout=protocol.remaining(deadline),
                env=env,
            )
        hits = set(keys(dest))
        if not hits <= queries:
            raise ValueError("Out-of-scope historical intersection")
        counts[name] = len(hits)
        blocked.update(hits)
    archives = experiment.plan.get("additional_exclusions", {})
    if sources["additional_exclusions"] != archives:
        raise ValueError("Wrong exclusion catalogue")
    if archives:
        counts["additional_exclusions"] = protect_archives(
            archives, queries, blocked, sources["lab"], deadline
        )
    with (out / "blocked.bin").open("xb") as stream:
        stream.writelines(sorted(blocked))
    return blocked, counts
