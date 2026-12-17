# Contact 03 · Development games

**December 17, 2026. Stop both candidates.** Neither [fourth-epoch export](suite-contact-fit-03.md) reached the [development threshold](suite-contact-03.md#evaluation) of +1.5 luck-adjusted mEq/game against the parent. Both upper 95% limits fell below that threshold. Keep the original 5L-Wide Prob5 parent, Stage 11R default and current routing. The second qualification receipt was never issued. Tier 1 seed 13387904 and all 58,528 sealed checker choices remain unused.

## Results

Each arm played the same parent on 5,000 common dice streams, once in each seat per stream. The experiment covered 20,000 cubeless money games at raw native 0-ply (NeonGammon 1-ply), using NEON in all phases without search, bearoff lookup or a specialist. Positive mEq/game favors the first named model. The primary contrast compares the two results against the same parent on each pair ID.

| Comparison | Raw mEq/game [95% CI] | Adjusted mEq/game [95% CI] | Luck z |
| --- | ---: | ---: | ---: |
| Broad minus parent | −6.30 [−16.35, +3.75] | −0.473 [−1.291, +0.345] | −1.141 |
| Targeted minus parent | −8.40 [−18.02, +1.22] | −1.069 [−1.855, −0.284] | −1.502 |
| Targeted minus broad | −2.10 [−10.74, +6.54] | −0.596 [−1.281, +0.089] | — |

Broad's small improvement on [teacher validation](suite-contact-fit-03.md#validation-against-the-training-teacher) did not yield a qualifying gain in games. Targeted lost strength against the parent on these development streams. The interval for targeted minus broad includes zero, so this run cannot establish a difference between the weighting strategies. These estimates cover one matched training seed and one development opponent.

The [game runner](../../experiments/head_to_head/variance.py) used seed 13387903 with namespace `puretd-cubeless-vr-v1` and pair IDs 0 through 4,999. It subtracted the frozen 4L reference's luck estimate from each candidate's signed payoff with coefficient 1. The correction covered all 553,201 broad and 554,275 targeted post-opening turns. Both absolute luck z values were below 3. Every game reached a legal single, gammon or backgammon outcome with the cube at 1. No games were discarded.

We averaged both legs of each pair before computing the means and 95% intervals (±1.96 sample standard errors over the 5,000 pair means). We also recomputed the results separately from the two archived arrays using Python's standard-library means and sample deviations. The adjusted scores, luck checks and paired contrast agreed with the runner to within 1e-10.

## Reservations and exclusions

The [driver](../../tools/suite03_play.py) ran at [PR #91's merge](https://github.com/HendrikReh/puretd/commit/dd13d7c64664ee488c31328eb07582af80f33f48) on the shared M4 Pro under `codex/suite-contact-03`. Each reservation used nine single-threaded workers with a 30-minute cap. The first decision allowed the second arm to finish. Only the second decision applies to qualification.

| Reservation | Seconds | Decision | Report SHA-256 |
| --- | ---: | --- | --- |
| `suite-contact-development-broad-03` | 102.53 | continue | `3eb1e6a7c4bd85f071dbe12754b88cc23d1c012c9808a497b39dfb361d0f8013` |
| `suite-contact-development-targeted-03` | 110.11 | stop | `e9ba6f9488e62d69ddcc4a306ba2f2651d1194c0739aeeca52c9ad44c72b2ff3` |

The [aggregate receipt](suite-contact-games-03.json) records the freeze, dice schedule, plans, reports and pair archive digests. Preserve each private `logs/<run ID>/` directory with the [frozen models](suite-contact-fit-03.md#training-and-verification). The archives contain pair results and replay settings. For future exclusions, reconstruct both seats with the exact frozen models and verify the saved payoffs, turn counts and luck before indexing roots and every legal successor in both orientations. Reserve these streams against future evaluation.

## Verify the archived results

Use the original Python environment and private logs at the PureTD root. This read-only check compares the archived games with the frozen settings, models and aggregate scores. It does not open the checker bank or run a game.

```sh
export SUITE_PURETD="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py="${VIRTUAL_ENV:?Activate the experiment environment}/bin/python"
PYTHONPATH=tools "$py" -B - <<'PY'
import json
from pathlib import Path
import suite02_play as play
import suite03_fit as fit
import suite_eval_stats as stats
import suite_queue
from suite_contact import checked

receipt = json.loads(Path("experiments/suite/suite-contact-games-03.json").read_bytes())
records = {r["run_id"]: r for r in suite_queue.status()["history"]}
_, spec, digest = play.frozen(fit.RUN)
assert digest == receipt["freeze_sha256"]
results, values = {}, {}
for arm in fit.ARMS:
    data = receipt["arms"][arm]
    record = records[data["run"]]
    folder = Path("logs") / data["run"]
    for key in ("plan", "report"):
        assert data[key + "_sha256"] == record[key + "_sha256"]
        checked(folder / (key + ".json"), data[key + "_sha256"])
    results[arm], values[arm] = play.audit(folder, arm, spec, "development", fit.RUN)
    assert results[arm] == data["scores"]
assert play.eligible(results) == receipt["passers"]
delta = stats.strength(values["targeted"] - values["broad"])
assert delta == receipt["targeted_minus_broad"]["adjusted"]
print(receipt["decision"], receipt["passers"])
PY
```
