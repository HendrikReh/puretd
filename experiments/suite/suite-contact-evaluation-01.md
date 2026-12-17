# Sealed contact comparison and direct games

On December 17, 2026 PureTD froze the two [selected candidates](suite-contact-01.md#development-results), the parent and the 4L luck reference before the first read of the held-out decisions. The [evaluation receipt](suite-contact-evaluation-01.json) has SHA-256 `b51d51e28c9202e585f70f7542b4821ddcdbcf2f062b3fa3a291c4824ee0f356`. It binds the test digest, model digests, code, engines, referee assets, routing, sample and uncertainty method. The split was opened only after the first successful reservation.

The [driver](../../tools/suite_evaluate.py) uses a separate Mac reservation for each phase. All four use owner `codex/suite-contact-evaluation`. The queue records the absolute plan and report paths. Local artifacts remain under `logs/suite-contact-evaluation-01/`. Preserve them before retiring the checkout. Never use the per-position scores, test games or successors to select or train another model.

| Reservation | Work |
| --- | --- |
| `suite-contact-tachi-01` | Independent TachiAI at BGBlitz 2-ply on all legal alternatives of 8,192 decisions, selected by the frozen hash order |
| `suite-contact-broad-01` | Broad against parent, 5,000 dice pairs |
| `suite-contact-targeted-01` | Targeted against parent on the same pair IDs and streams |
| `suite-contact-gnubg-01` | GNUbg native 2-ply on all 59,105 decisions, with a second summary restricted to the identical TachiAI sample |

## Decision

**Stop both candidates at Tier 1.** Keep the original 5L-Wide Prob5 parent, existing routing and Stage 11R default. Against the common parent, the upper 95% limits of both adjusted estimates are below the +1.5 mEq/game screening requirement. The modest improvement in GNUbg checker PR did not translate into an established playing-strength gain. Neither the primary contrast nor the independent referee establishes an advantage for targeted weighting. No Tier 2 games or model changes followed.

## Sealed checker results

All 59,105 decisions and 1,266,755 legal alternatives passed the coverage checks. Of the 3,072 reserved games, 3,051 contributed retained decisions. The independent sample covered 176,742 alternatives from 2,705 games. All three models made identical choices across referee runs on every shared decision. The models could still disagree with each other.

| Referee and sample | Parent PR [95% CI] | Broad PR [95% CI] | Targeted PR [95% CI] |
| --- | --- | --- | --- |
| GNUbg full | 0.82393 [0.79519, 0.85311] | 0.80313 [0.77545, 0.83173] | 0.80337 [0.77604, 0.83202] |
| GNUbg matched | 0.82362 [0.75295, 0.89697] | 0.77358 [0.70760, 0.83815] | 0.77623 [0.71056, 0.84091] |
| TachiAI matched | 1.56251 [1.45558, 1.67255] | 1.53322 [1.42741, 1.64274] | 1.53959 [1.43313, 1.64892] |

**Primary contrast.** Targeted minus broad was +0.00024 [−0.00237, +0.00290] PR. The two networks disagreed on 72 of 59,105 decisions. On the shared 8,192 decisions the contrast was +0.00266 [−0.00354, +0.00968] with GNUbg and +0.00637 [−0.00294, +0.01709] with TachiAI.

The next tables show paired PR differences [95% CI]. The disagreement count compares targeted with broad. Slot 8 is attacking vs anchoring, 13 is anchoring vs racing, and 1 is racing vs racing with contact.

### GNUbg native 2-ply

| Group | Decisions | Disagreements | Targeted − broad | Broad − parent | Targeted − parent |
| --- | ---: | ---: | --- | --- | --- |
| All | 59,105 | 72 | +0.00024 [−0.00237, +0.00290] | −0.02080 [−0.03093, −0.01078] | −0.02056 [−0.03072, −0.01047] |
| 8 | 7,278 | 3 | +0.00305 [0.00000, +0.00718] | −0.04610 [−0.07797, −0.01684] | −0.04304 [−0.07467, −0.01376] |
| 13 | 4,587 | 7 | +0.00011 [−0.00801, +0.01130] | −0.01447 [−0.05555, +0.02459] | −0.01436 [−0.05398, +0.02454] |
| 1 | 5,536 | 23 | +0.00688 [−0.00513, +0.02155] | +0.00354 [−0.03884, +0.04507] | +0.01041 [−0.02847, +0.04942] |
| Three targets | 17,401 | 33 | +0.00350 [−0.00126, +0.00912] | −0.02197 [−0.04405, −0.00058] | −0.01847 [−0.03968, +0.00210] |
| Remaining | 41,704 | 39 | −0.00112 [−0.00426, +0.00192] | −0.02031 [−0.03172, −0.00917] | −0.02143 [−0.03317, −0.00988] |

### TachiAI at BGBlitz 2-ply

| Group | Decisions | Disagreements | Targeted − broad | Broad − parent | Targeted − parent |
| --- | ---: | ---: | --- | --- | --- |
| All | 8,192 | 17 | +0.00637 [−0.00294, +0.01709] | −0.02930 [−0.07149, +0.01295] | −0.02292 [−0.06483, +0.01925] |
| 8 | 1,027 | 2 | +0.00028 [−0.03244, +0.03389] | −0.06509 [−0.14719, +0.00136] | −0.06481 [−0.14618, +0.00170] |
| 13 | 613 | 1 | −0.00495 [−0.01560, 0.00000] | −0.00176 [−0.03191, +0.02520] | −0.00671 [−0.03872, +0.02190] |
| 1 | 807 | 5 | +0.00700 [−0.02475, +0.04260] | +0.19222 [+0.01605, +0.37549] | +0.19922 [+0.01405, +0.38721] |
| Three targets | 2,447 | 8 | +0.00119 [−0.01620, +0.01937] | +0.03563 [−0.03212, +0.10375] | +0.03682 [−0.03342, +0.10790] |
| Remaining | 5,745 | 9 | +0.00858 [−0.00251, +0.02207] | −0.05695 [−0.10910, −0.00497] | −0.04837 [−0.10020, +0.00356] |

**Subgroup caution.** On the same 807 slot 1 decisions, GNUbg gave broad −0.04286 [−0.13018, +0.02985] and targeted −0.04591 [−0.13520, +0.02870] against the parent. TachiAI scored both candidates worse. Only 37 broad and 38 targeted picks differed from the parent there. Subgroup intervals are pointwise, with no adjustment for multiple comparisons. Treat this as a diagnostic and keep these positions outside future fitting.

## Direct paired games

Each row covers 5,000 pairs, or 10,000 cubeless games, against the same parent. Values are mEq/game [95% CI].

| Candidate | Raw | Luck-adjusted | Luck z | Decision |
| --- | --- | --- | ---: | --- |
| Broad | +1.200 [−9.982, +12.382] | −0.372 [−1.234, +0.490] | 0.276 | Stop |
| Targeted | +1.100 [−10.032, +12.232] | −0.202 [−1.067, +0.663] | 0.229 | Stop |

The adjusted targeted-minus-broad difference against the common parent was +0.171 [−0.054, +0.395] mEq/game. Both runs passed the luck and payoff checks. Maximum absolute raw payoff was three points. Every post-opening turn received the frozen luck correction. Recomputing both summaries from the saved pairs reproduced the means, standard errors and confidence limits.

## Audit trail

All reservations closed. The two referee reports record completed comparisons. The two strength reports record the screening decisions. The private summary at `logs/suite-contact-evaluation-01/summary.json` has SHA-256 `e382bef5cc87c62ee3a06cffb9dd10e9d1e4a3a0a37348939fb2d0ad303a88a2`.

| Report in the run folder | SHA-256 |
| --- | --- |
| `tachi/report.json` | `b7c58e18d125e1a2812a84d23bdbb56fb35de6cbffe32fdc7164416e53f76a91` |
| `broad/report.json` | `0c2050690ba052441f899094a6bee87a67eab92801efd6e13ccb60202526d989` |
| `targeted/report.json` | `137d9dab2d17eb96f110eddb9d08aa4cdeda554f6758e707b1cdbd444f832e2d` |
| `gnubg/report.json` | `b4389e55ccec9e21cc03a3e62c1abe8299b8d127844c5394d2041add7f78a53b` |

## Reading the evidence

The native checker evaluator uses raw Prob5 at PureTD 0-ply, equivalent to NeonGammon 1-ply. Each network chooses from the same complete legal lists. Exact endings take precedence. No specialist, cube, bearoff lookup or search enters the model choices. TachiAI separately checks the legal sets. GNUbg is the training teacher. Its full comparison is the prespecified primary measure. TachiAI supplies a separate control. Do not combine grades across referees.

The [paired estimates](../../tools/suite_eval_stats.py) use 500 times mean mover-equity loss. Each decision contributes once, including zero differences when two models agree. The 95% percentile intervals resample the same 3,072 games with replacement 10,000 times using PCG64 seed 1309101. Recompute the decision denominator for each subgroup within every draw. Negative PR differences favor the first model. A difference spanning zero remains unresolved.

The direct games use cubeless money scoring and the single-pass NEON implementation of [variance.py](../../experiments/head_to_head/variance.py). Swap sides within each pair. Seed 13087903 supplies 5,000 common dice streams per experiment. Both use the same frozen 4L model to correct post-opening luck with coefficient one. Positive mEq/game favors the candidate. Report raw and adjusted means with normal 95% intervals over the independent pair means. The paired difference between experiments compares two results against the same parent. The candidates never play each other here.

The [Tier 1 screen](../../docs/evaluation-and-gates.md#3-three-tier-promotion-gate-protocol) requires healthy diagnostics, a positive upper bound and at least +1.5 adjusted mEq/game. Also check the positive lower bound used in the [Stage 12.4 write-up](../grandmaster/STAGE124.md#direct-paired-games). No automatic promotion, new pairs or retuning follows this run.

## Reproducibility

The launch below documents the one-time run from the PureTD task checkout with the pinned Python environment, the completed private development runs and a local BGBlitz installation. The existing run IDs and opened test data cannot supply a new independent trial. Read the stored reports instead of repeating the invocation.

```sh
set -e
bash c_api/build.sh neon
tools=logs/suite-contact-fit-tools-01
git -C "$DOJO_REPO" archive -o "$PWD/$tools/rules.tar" \
  04169f978a5d8328ccda9276b9f7044ff637ef44 shared/configuration-options.json
tar -xf "$tools/rules.tar" -C "$tools/neondojo"
CARGO_TARGET_DIR="$PWD/$tools/target" cargo build --locked --release -j 3 \
  --manifest-path "$tools/neondojo/Cargo.toml" -p neondojo-tachiai --example stage124_referee
python3 -B tools/suite_evaluate.py freeze --tachi "$tools/target/release/examples/stage124_referee"
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
caffeinate -i python3 -Bu tools/suite_evaluate.py run \
  --sha256 b51d51e28c9202e585f70f7542b4821ddcdbcf2f062b3fa3a291c4824ee0f356
```

The local freeze contains no model bytes. Its private paths file points to the pinned assets. Each copied checkpoint and re-export is read-only. Validate the queue report digests and each report's file digests before analysis. Check `progress.json` for the current phase and `summary.json` for the four final reports.
