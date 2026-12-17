# Contact 03 · Where the candidates lost equity

**December 17, 2026. Keep the parent.** The [development games](suite-contact-games-03.md) lost most of their equity in ordinary contact. Changing only the routing would have left both candidates short of +1.5 mEq/game. Fresh rolls from the changed moves did not reproduce a clear overall loss for either candidate. Both still lost equity in racing positions with contact. The [Contact 04 proposal](suite-contact-04.md) tests whether learning from negative continuations reduces regressions.

This retrospective diagnosis used the **20,000 archived development games** and a separate check of the old training review. No Tier 1 streams or sealed checker positions were opened. Neither candidate advances.

## Which moves accounted for the losses?

On each candidate turn the [replay](../../tools/suite_replay.py) also asked what the parent would play. When they differed, we played out the two afterstates with the frozen parent on both sides. The opponent rolled next. Both paths used identical dice and the original 4L luck correction through convergence or terminal. The game rules stayed at native 0-ply cubeless NEON with no bearoff lookup or specialist. The [Stage 11R router](../../tools/suite_route.rs) identified the phase **before** the move.

**Archived** uses the exact remaining dice. Each difference measures one more candidate move before handing play back to the parent. Summing these differences within each game and averaging the two seats cancels parent self-play. Both raw and adjusted scores reproduced every original pair mean within 1e−10. The full replay also matched each payoff, turn count and signed luck correction within 1e−11.

**Extra** uses eight new paired streams for each of 5,387 distinct changes with game context, giving 43,096 paired continuations. Identical changes at the same pair, seat and turn shared dice across arms. We averaged the eight results before summing within each game. These are estimates on the positions actually visited. They cannot establish performance on fresh games.

All game effects are candidate gains in **luck-adjusted mEq per original game**. Intervals use ±1.96 sample standard errors across 5,000 pair means, including zero contributions. Subgroup intervals are pointwise and exploratory. The three phase rows sum to the total before rounding.

| Root group | Broad changes | Broad archived | Broad extra | Targeted changes | Targeted archived | Targeted extra |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 4028 | −0.473 [−1.291, +0.345] | −0.203 [−0.543, +0.137] | 3814 | −1.069 [−1.855, −0.284] | +0.013 [−0.310, +0.335] |
| Ordinary contact, slots 1–16 | 2470 | −0.452 [−1.187, +0.284] | −0.289 [−0.598, +0.020] | 2285 | −0.972 [−1.685, −0.258] | −0.059 [−0.351, +0.233] |
| Pure race, slot 0 | 1320 | +0.007 [−0.043, +0.058] | +0.009 [−0.015, +0.033] | 1298 | +0.021 [−0.027, +0.070] | +0.004 [−0.019, +0.028] |
| Specialist positions, slots 17–23 | 238 | −0.029 [−0.397, +0.340] | +0.077 [−0.057, +0.210] | 231 | −0.119 [−0.459, +0.221] | +0.068 [−0.068, +0.203] |

Targeted's estimate rose by +1.082 [+0.272, +1.892] on extra rolls. Its archived deficit against Broad of −0.596 [−1.281, +0.089] became +0.216 [−0.047, +0.478]. Neither contrast establishes a benefit from assigning 15% of the ranking weight to confirmed changes. In both arms, 2,455 identical changes contributed −0.549 on the original dice and −0.081 on extra dice. The remaining changes contributed +0.076 for Broad and −0.520 for Targeted on the original dice.

### Inside ordinary contact

| Root group | Broad changes | Broad archived | Broad extra | Targeted changes | Targeted archived | Targeted extra |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 14 · anchoring vs attacking | 165 | −0.332 [−0.661, −0.002] | +0.034 [−0.097, +0.165] | 148 | −0.229 [−0.538, +0.079] | +0.054 [−0.058, +0.165] |
| 1 · racing vs racing with contact | 544 | −0.115 [−0.299, +0.069] | −0.160 [−0.256, −0.065] | 487 | −0.114 [−0.275, +0.047] | −0.132 [−0.220, −0.045] |
| ↳ Slot 1, turns 0–19 | 282 | −0.159 [−0.281, −0.036] | −0.112 [−0.175, −0.049] | 236 | −0.120 [−0.235, −0.006] | −0.087 [−0.145, −0.030] |
| ↳ Slot 1, turns 20 onward | 262 | +0.044 [−0.095, +0.182] | −0.049 [−0.117, +0.020] | 251 | +0.007 [−0.107, +0.121] | −0.045 [−0.110, +0.020] |
| 2 · racing vs attacking | 98 | −0.051 [−0.148, +0.045] | −0.049 [−0.108, +0.011] | 107 | −0.124 [−0.237, −0.012] | −0.061 [−0.115, −0.008] |

Slot 14 was the largest single debit for both candidates on the original dice. Its loss disappeared on extra rolls. **Slot 1** showed the clearest repeat across arms. The [earlier Contact 01 analysis](suite-contact-diagnosis-01.md#what-happened-when-the-parent-played-on) also estimated losses of −0.139 and −0.147 there. Slot 1 still has contact and differs from pure racing. The timing split counts both sides from the opening roll at turn zero. We examined it after seeing the aggregate result. The [full breakdown](suite-contact-diagnosis-03.json) includes every slot with changes. No subgroup informed a deployment or checkpoint selection.

### Would changing the routing have helped?

On the same dice we also replayed two policies, each with the parent handling every other root and always playing the opposing seat. Paths can diverge after a changed move, so a policy result can differ from the sum of changes on the original path.

| Policy | Broad | Targeted |
| --- | ---: | ---: |
| Ordinary contact only | −0.502 [−1.239, +0.235] | −0.959 [−1.674, −0.244] |
| Outside ordinary contact only | −0.122 [−0.506, +0.262] | −0.183 [−0.531, +0.165] |
| Full minus ordinary contact only | +0.029 [−0.352, +0.409] | −0.111 [−0.457, +0.235] |

Both ordinary-contact-only upper bounds remained below +1.5. Pure races account for roughly one third of changes, but their contribution on extra rolls was close to zero. This evidence does not justify a routing change.

## Why the referee estimates were optimistic

A second legal generator checked the slot, legal count and both chosen boards at each distinct comparison. GNUbg native 2-ply graded the two selected moves and TachiAI at BGBlitz 2-ply graded the full legal list. We graded 5,302 distinct comparisons, restoring multiplicity for all 7,842 changes. The remaining non-forced choices and all forced turns contributed zero. The local estimates sum mover equity differences on the visited boards. They depend on each referee's view of future play.

| Arm | Changes / own non-forced choices | GNUbg local | TachiAI local | Extra parent play |
| --- | ---: | ---: | ---: | ---: |
| Broad | 4,028 / 220,069 | +0.541 [+0.368, +0.714] | +0.933 [+0.663, +1.203] | −0.203 [−0.543, +0.137] |
| Targeted | 3,814 / 220,245 | +0.386 [+0.222, +0.549] | +0.588 [+0.344, +0.832] | +0.013 [−0.310, +0.335] |

On extra rolls the changes both referees preferred earned less than +0.53 mEq/game for each candidate. Losses on moves both judges opposed nearly cancelled those gains. These groups describe the observed choices. Dropping one group would change future positions and would require a new experiment.

| Referee view | Broad changes | Broad archived | Broad extra | Targeted changes | Targeted archived | Targeted extra |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Both prefer candidate | 1295 | +0.572 [+0.083, +1.062] | +0.436 [+0.220, +0.651] | 1182 | +0.353 [−0.103, +0.808] | +0.528 [+0.330, +0.726] |
| Both prefer parent | 893 | −0.756 [−1.172, −0.339] | −0.478 [−0.638, −0.318] | 912 | −0.864 [−1.290, −0.438] | −0.523 [−0.684, −0.362] |
| Split or tied | 1840 | −0.290 [−0.845, +0.264] | −0.161 [−0.371, +0.050] | 1720 | −0.558 [−1.102, −0.014] | +0.008 [−0.190, +0.205] |

Even making up the observed losses in slot 1 alone would fall well short of the screening threshold. The next proposal tests a change to the training target across all ordinary contact slots and tracks slot 1 separately.

## Reproduction and exclusions

The [Contact 03 driver](../../tools/suite03_diagnose.py) used the [merged development archive](https://github.com/HendrikReh/puretd/pull/92), owner `codex/suite-contact-03`, seed 13387903 and the same frozen models. Each job had its own 30-minute reservation. Replay and continuation used nine single-threaded workers, referee grading used six. The two `continue` decisions allowed the next diagnostic step only. The final decision was `stop`.

| Run | Report SHA-256 |
| --- | --- |
| `suite-contact-replay-03` | `a74dcf0249cb210fff9cd8d58ea4189eb2f87e5b5139643a6bfb11ca895415dd` |
| `suite-contact-diagnosis-03` | `8b827481519e2fa93abe01552c1f4e5efae4777d79fb0e82316a476c83de9d66` |
| `suite-contact-continuation-03` | `e908607b83b8b0b924aa8157e20173c373702d2a0234ea89492b5aaff466bddd` |

See the [aggregate record](suite-contact-diagnosis-03.json) for the plan, archive and report hashes, results and the [training-only check](suite-contact-04.md#evidence-for-the-target). The [audit](../../tools/suite_audit_diagnosis_03.py) reads the original private logs without starting workers. From the originating PureTD checkout with its Python 3.14 environment active, run

```sh
export SUITE_PURETD="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py="${VIRTUAL_ENV:?Activate the experiment environment}/bin/python"
"$py" -B tools/suite03_diagnose.py verify | diff -u experiments/suite/suite-contact-games-03.json -
"$py" -B tools/suite_audit_diagnosis_03.py | diff -u experiments/suite/suite-contact-diagnosis-03.json -
```

Preserve the private `logs/<run ID>/` folders. The replay archive includes 373,231 board-roll records across the original and restricted policies with within-pair caching. The continuation archive adds 1,796,384 records. Each `roots.bin` record contains the 26-byte roller-relative board and two dice. Expand through all legal successors in both orientations for exclusion. Keep every observed path and per-move result out of model fitting, selection and future evaluations.
