"""Prepare the comparison without playing games. Explicit stage commands reserve one arm."""

import argparse
import hashlib
import json
import sys

import suite02 as protocol
import suite02_play as play
import suite03_fit as fit

RUN = fit.RUN


def prepare():
    """Verify the exact exported files, reviewed bank, validation picks and dice schedule."""
    result = fit.audit()
    spec = result["freeze"]
    folder = protocol.LOG / result["run"]
    sys.path.insert(0, str(protocol.ROOT))
    try:
        from experiments.head_to_head.variance import pair_seed
    finally:
        sys.path.pop(0)
    planned = {}
    for stage, details in spec["comparison"]["stages"].items():
        settings = details["strength"]
        seeds = (pair_seed(settings["seed"], i) for i in range(settings["pairs"]))
        digest = hashlib.sha256(
            b"".join(s.to_bytes(8, "little") for s in seeds)
        ).hexdigest()
        if digest != details["pair_seeds_sha256"]:
            raise ValueError("Variance runner and comparison seeds disagree")
        planned[stage] = {}
        for arm in fit.ARMS:
            run = RUN.run_id(stage + "-" + arm)
            args = play.arguments(
                folder / "models", protocol.LOG / run, arm, stage, RUN
            )
            planned[stage][arm] = {"run": run, "args": args}
    return {"freeze_sha256": result["freeze_sha256"], "plan": planned}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "development", "tier1"])
    parser.add_argument("arm", nargs="?", choices=fit.ARMS)
    args = parser.parse_args()
    if args.stage == "prepare":
        if args.arm:
            parser.error("Preparation checks both arms")
        print(json.dumps(prepare(), indent=2, allow_nan=False))
    else:
        if not args.arm:
            parser.error("Specify the arm to play")
        prepare()
        play.screen(args.stage, args.arm, experiment=RUN)
