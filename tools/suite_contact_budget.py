"""Reproduce the Contact 03 budget from whole-game totals or private development scores."""

import argparse
import json
import math
import statistics
from dataclasses import asdict, dataclass

import suite_contact as study

DEPTHS = (32, 48, 56, 64)
SOURCE = study.load(
    study.SUITE / "suite-contact-results-02.json",
    "a220e95e10b8db9302682757bf18713fa314128d18af0a8038e42ba1ed9e763e",
)
OLD = study.load(study.SUITE / "suite-contact-02.json", SOURCE["protocol_sha256"])
TRAIN = OLD["partition"]["train"]
RULE = OLD["review"]
CONFIRMED = RULE["confirmed_ranking_share"] * TRAIN["decisions"]
MINIMUM = math.ceil(CONFIRMED / 9.6)
REVIEW = SOURCE["review"]["results"]
BLOCK = 64
CAP = 6144


@dataclass(frozen=True)
class Totals:
    """For each game x counts opportunities and y counts successes."""

    games: int
    x: int
    y: int
    xx: int
    xy: int
    yy: int

    @classmethod
    def collect(cls, x, y):
        pairs = list(zip(x, y, strict=True))
        if any(not 0 <= b <= a for a, b in pairs):
            raise ValueError("Invalid per-game counts")
        return cls(
            len(pairs),
            sum(a for a, _ in pairs),
            sum(b for _, b in pairs),
            sum(a * a for a, _ in pairs),
            sum(a * b for a, b in pairs),
            sum(b * b for _, b in pairs),
        )

    @property
    def rate(self):
        return self.y / self.x

    @property
    def variance(self):
        p = self.rate
        residual = self.yy - 2 * p * self.xy + p**2 * self.xx
        return self.games / (self.games - 1) * residual / self.x**2

    def bounds(self, n):
        """Normal prediction accounting for the pilot and a new independent bank."""
        half = 1.96 * math.sqrt(self.variance * n * (self.x + n))
        return n * self.rate - half, n * self.rate + half

    def needed(self, minimum):
        """Smallest review count whose lower prediction reaches the minimum."""
        if self.rate <= 1.96 * math.sqrt(self.variance):
            raise ValueError("Insufficient evidence for a finite budget")
        lo, hi = 0, math.ceil(minimum / self.rate)
        while self.bounds(hi)[0] < minimum:
            hi *= 2
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self.bounds(mid)[0] < minimum:
                lo = mid
            else:
                hi = mid
        return hi


def records(phase, name):
    receipt = SOURCE[phase]
    path = study.ROOT / "logs" / receipt["run"] / name
    with study.checked(path, receipt["results"]["files"][name]).open("rb") as stream:
        for line in stream:
            yield json.loads(line)


def rebuild():
    """Only training and its 64-pair reviews. No validation, test or additional play."""
    games = range(TRAIN["first"], TRAIN["first"] + TRAIN["games"])
    train, eligible, reviewed = ([0] * len(games) for _ in range(3))
    confirmed = {n: [0] * len(games) for n in DEPTHS}

    def index(row):
        if row["game"] not in games:
            raise ValueError("Outside the training partition")
        return row["game"] - games.start

    for row in records("labels", "train.jsonl"):
        i = index(row)
        train[i] += 1
        gap = max(row["eq"]) - row["eq"][row["parent"]]
        eligible[i] += int(1000 * gap >= RULE["gap_mEq_inclusive"])
    for row in records("review", "reviews.jsonl"):
        i = index(row)
        reviewed[i] += 1
        if len(row["scores"]) != RULE["paired_trials"]:
            raise ValueError("Incomplete paired review")
        for n in DEPTHS:
            scores = row["scores"][:n]
            gain = 1000 * statistics.fmean(scores)
            se = 1000 * statistics.stdev(scores) / math.sqrt(n)
            passed = (
                gain >= RULE["min_gain_mEq"] and gain > RULE["min_se_exclusive"] * se
            )
            if n == RULE["paired_trials"] and passed != row["confirmed"]:
                raise ValueError("Confirmation drift")
            confirmed[n][i] += int(passed)
    return {
        "eligible": asdict(Totals.collect(train, eligible)),
        "confirmed": {
            str(n): asdict(Totals.collect(reviewed, y)) for n, y in confirmed.items()
        },
    }


def cost(count, pairs):
    trials = count * pairs
    baseline = SOURCE["review"]["seconds"] / (REVIEW["trial_plays"] / 2)
    return {
        "choices": count,
        "paired_trials": trials,
        "play_outs": 2 * trials,
        "estimated_minutes": round(trials * baseline / 60, 2),
    }


def estimate(totals):
    supply = Totals(**totals["eligible"])
    rates = {n: Totals(**totals["confirmed"][str(n)]) for n in DEPTHS}
    full = rates[RULE["paired_trials"]]
    if (
        supply.x != TRAIN["decisions"]
        or supply.y != REVIEW["eligible"]
        or supply.games != TRAIN["games"]
        or full.y != REVIEW["confirmed"]
        or any(
            t.games != supply.games or t.x != REVIEW["reviewed"] for t in rates.values()
        )
        or MINIMUM != RULE["min_confirmed"]
    ):
        raise ValueError("Counts disagree with Contact 02")
    target = math.ceil(full.needed(MINIMUM) / BLOCK) * BLOCK
    expected = min(supply.y, CAP)
    return {
        "minimum_confirmed": MINIMUM,
        "supply_prediction": [round(x, 2) for x in supply.bounds(supply.x)],
        "prefixes": {
            str(n): {
                "rate": round(t.rate, 8),
                "rate_se": round(math.sqrt(t.variance), 8),
                "mean_only": math.ceil(MINIMUM / t.rate),
                "with_margin": t.needed(MINIMUM),
                "lower_at_previous_supply": round(t.bounds(expected)[0], 2),
            }
            for n, t in rates.items()
        },
        "budgets": {
            key: {
                **cost(m, RULE["paired_trials"]),
                "expected_confirmed": round(m * full.rate, 2),
                "prediction": [round(x, 2) for x in full.bounds(m)],
            }
            for key, m in (
                ("rounded_target", target),
                ("previous_supply", expected),
                ("cap", CAP),
            )
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Read the two pinned private development files",
    )
    args = parser.parse_args()
    if args.rebuild:
        moments = rebuild()
    else:
        path = study.SUITE / "suite-contact-sizing-03.json"
        moments = json.loads(path.read_bytes())["game_totals"]
    print(
        json.dumps(
            {"game_totals": moments, "estimates": estimate(moments)},
            indent=2,
            allow_nan=False,
        )
    )
