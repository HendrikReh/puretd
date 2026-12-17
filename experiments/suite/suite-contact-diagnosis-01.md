# Why the checker gain missed the playing-strength gate

**December 17, 2026. Keep the parent.** The checker gain was small relative to the gate. When both sides played on with the parent, improvements on some changed moves were offset by losses on others. Eight additional paired continuations per change gave −0.038 mEq/game for broad and −0.055 for targeted, both consistent with zero. This retrospective investigation uses only the [already opened comparison](suite-contact-evaluation-01.md) and its archived games. It does not change either Tier 1 stop or supply new qualification games.

The [next proposed experiment](suite-contact-02.md) uses new development games, a matched control and a direct strength check before opening a fresh checker test.

## How large was the gain?

The original test used 59,105 retained ordinary contact decisions from Stage 11R games. The direct screen used the raw networks on every turn against the parent. The two populations differ in generator, overlap filtering, repeated positions and phases. A lower checker PR and a higher whole-game score have opposite signs.

| Candidate | GNUbg PR change | Changed picks | Own non-forced ordinary contact choices per game | Linear scale in mEq/game |
| --- | ---: | ---: | ---: | ---: |
| Broad | −0.02080 | 1,046 | 16.6903 | +0.694 |
| Targeted | −0.02056 | 1,048 | 16.6847 | +0.686 |

PR is 500 times mean mover equity loss. A gain of 0.0208 PR corresponds to **0.0416 mEq per eligible decision**. Reaching +1.5 mEq/game at that rate would require 36 comparable decisions per player per game. At the observed frequency it would require roughly 0.045 PR. The table multiplies the unrounded PR change by −2 and the actual decision frequency. This is a scale check only. It assumes transfer between populations and that the judge values the subsequent play accurately.

The targeted scheme changed little. Only 634 of 79,503 training decisions received extra ranking weight. Their share rose from 0.797% to 1.582%. Probability and drift terms were unchanged. The two exports differed on only 72 of 59,105 test choices. Targeted minus broad was +0.00024 PR [−0.00237, +0.00290] and +0.171 [−0.054, +0.395] adjusted mEq/game against the common parent. There is no demonstrated targeting advantage.

## Did other phases erase a contact gain?

[Replay](../../tools/suite_replay.py) used the original seed 13087903 and pair IDs 0–4,999. It reproduced every raw payoff, turn count and signed luck correction within 1e−11 across both original 10,000-game arms. It then played the same pairs with the candidate active only on ordinary contact roots or only on the complementary roots. The original parent handled all other moves and always played the opposing seat. These are policy comparisons on shared dice. Paths can diverge after a changed move.

All game effects here and below are candidate gains in mEq per original game. Intervals use ±1.96 sample standard errors across 5,000 swapped-seat pair means. Each paired contrast is formed before computing its interval. The raw Prob5 networks play at PureTD 0-ply, equivalent to NeonGammon 1-ply, without cube, bearoff or search. The 4L reference corrects every post-opening roll including passes. The [pinned router](../../tools/suite_route.rs) classifies the board before play. Slot 0 is a pure race, slots 1–16 ordinary contact and slots 17–23 specialist positions. No specialist played these games.

| Policy or contrast | Broad adjusted [95% CI] | Targeted adjusted [95% CI] |
| --- | ---: | ---: |
| Original full | −0.372 [−1.234, +0.490] | −0.202 [−1.067, +0.663] |
| Ordinary contact only | −0.265 [−1.074, +0.545] | −0.085 [−0.895, +0.725] |
| Outside ordinary contact only | −0.194 [−0.541, +0.152] | −0.189 [−0.541, +0.162] |
| Full minus ordinary contact only | −0.108 [−0.435, +0.219] | −0.117 [−0.448, +0.214] |

About 38% of actual move changes were outside ordinary contact. Restricting the policy still left both upper limits below +1.5. The small negative marginal effects outside ordinary contact remain uncertain. The evidence does not support blaming race or specialist play for the shortfall.

## Did the judges still favor the moves played?

[The path comparison](../../tools/suite_diagnose.py) checked all 8,391 changes on the original candidates' turns against the move the parent would choose on that same board and roll. A second legal generator checked the slot, legal count and both afterstates. TachiAI checked every legal alternative at BGBlitz 2-ply. GNUbg native 2-ply scored the two selected plays with its original training settings. Identical requests across paths were scored once, giving 4,316 distinct comparisons. Count each occurrence and assign zero to agreements and forced turns. Sum local differences within the game. These are referee estimates, with no guarantee that the value of carrying on against this parent matches either estimate.

| Candidate and phase | Changed / non-forced | GNUbg local gain [95% CI] | TachiAI local gain [95% CI] |
| --- | ---: | ---: | ---: |
| Broad overall | 4,204 / 219,714 | +0.557 [+0.377, +0.738] | +0.930 [+0.660, +1.200] |
| Broad ordinary contact | 2,599 / 166,903 | +0.472 [+0.311, +0.633] | +0.722 [+0.479, +0.966] |
| Targeted overall | 4,187 / 219,699 | +0.555 [+0.375, +0.734] | +0.890 [+0.619, +1.161] |
| Targeted ordinary contact | 2,591 / 166,847 | +0.460 [+0.300, +0.621] | +0.712 [+0.466, +0.957] |

Both judges still favored the changed plays overall. Switching populations or fitting to GNUbg alone cannot fully explain the shortfall. On the original 8,192 matched decisions, subtracting GNUbg's candidate-minus-parent PR difference from TachiAI's gave +0.0207 [−0.0180, +0.0594] for broad and +0.0245 [−0.0148, +0.0633] for targeted. The paired game bootstrap uses the original 10,000 draws and seed 1309101.

**One signal worth checking on fresh data.** In slot 1, racing vs racing with contact, those judge differences were +0.2351 [+0.0667, +0.4138] and +0.2451 [+0.0667, +0.4350] PR on 807 decisions. On actual game paths TachiAI also disfavored the slot 1 changes by 0.137 and 0.117 mEq/game respectively. These subgroup intervals are pointwise and exploratory. Keep slot 1 separate from pure races. No slot was selected for retraining from these comparisons.

## What happened when the parent played on?

At each actual deviation, [the continuation driver](../../tools/suite_continuation.py) takes the candidate's move on one board and the parent's on another. It then plays the frozen parent on **both sides** from both boards. The opponent rolls next. Correct luck on every remaining roll and stop at terminal outcomes or when the paths coincide.

On the original remaining dice, the differences telescope. Each term measures the change from letting the candidate make one more decision before handing play back to the parent. Adding the terms gives full candidate play minus parent self-play. The parent self-play scores cancel when the two seats are averaged. Both raw and adjusted scores reproduced **all 5,000 original pair means in each arm** within 1e−10.

For a separate estimate, restart eight independent paired streams at each change. Match by pair, leg, turn and both afterstates, sharing dice between arms on identical changes. There were 4,412 distinct comparisons with game context, or 35,296 extra paired continuations. Average these eight within each change, sum within each leg and average the two legs. The denominator remains 5,000 original pairs. The original dice are excluded from this estimate.

| Contribution on extra dice | Broad [95% CI] | Targeted [95% CI] |
| --- | ---: | ---: |
| Overall | −0.038 [−0.407, +0.331] | −0.055 [−0.425, +0.314] |
| Ordinary contact | −0.122 [−0.465, +0.221] | −0.132 [−0.473, +0.209] |
| Of which slot 1 | −0.139 [−0.230, −0.048] | −0.147 [−0.237, −0.058] |
| Pure race | +0.041 [+0.016, +0.066] | +0.045 [+0.019, +0.070] |
| Specialist positions | +0.043 [−0.098, +0.184] | +0.032 [−0.115, +0.179] |

These contributions use the original full-policy paths. A contact-only policy can reach different positions. Its game result and the contact contribution therefore need not coincide. The extra-dice minus original contrasts were +0.334 [−0.572, +1.240] and +0.146 [−0.763, +1.056]. The original negative signs may reflect sampling variation. The repeats still give no indication of a gain near the gate.

**Where gains canceled.** Grouping the same changes by both judges' strict preferences gives the following exploratory breakdown. An exact tie under either judge enters the last row. Each entry is a contribution per original game, including zeros. The three rows sum to the overall effect before rounding.

| Judgment on the changed move | Broad [95% CI] | Targeted [95% CI] |
| --- | ---: | ---: |
| Both favor candidate | +0.629 [+0.396, +0.862] | +0.599 [+0.367, +0.831] |
| Both favor parent | −0.502 [−0.689, −0.315] | −0.497 [−0.685, −0.309] |
| Split or tied | −0.165 [−0.377, +0.047] | −0.158 [−0.370, +0.054] |

Using the same pair IDs, the extra-dice estimate fell below the summed GNUbg grades by 0.596 [0.231, 0.960] and 0.610 [0.245, 0.975] mEq/game. It fell below TachiAI by 0.968 [0.537, 1.400] and 0.945 [0.512, 1.379]. The judges valued positions under their respective continuations. The direct screen rewards outcomes against this specific parent. This limits transfer even when both judges prefer the changes on average.

The most useful next test is to give more influence to training moves whose value survives parent play. Track the cost of new regressions alongside gains. These retrospective results cannot tell us whether the proposed weighting will work or establish transfer to other opponents, deeper search, cubeful play or the app.

## Audit trail

All three reservations under `codex/suite-contact-diagnosis` finished with `stop`. The two candidates remain stopped. Each private directory is under `logs/` in the originating PureTD worktree. Preserve the directories and the [original evaluation](suite-contact-evaluation-01.md#audit-trail) before retiring it.

| Run ID | Plan SHA-256 | Report SHA-256 |
| --- | --- | --- |
| `suite-contact-replay-01` | `07c4a84e75733985bee7018642f4cf499bb51b63b4e539f9253fb792560a31a9` | `6694c3865868bc68015afd9263333fec744fe1e4d2e4fd2809b4d9fd9b2549e0` |
| `suite-contact-diagnosis-01` | `bf35ca86749095f8be52f372411db46dc3421a1e4062e13aa5ec8e48dbd67d5f` | `6cbed1101480f7e0d73c188b0c23789fc60ebd3142c1ec45a725964de87e249f` |
| `suite-contact-continuation-01` | `026706aab9245baa5568bc5f65d200d5e31b197123dba790a8d83728e4b6c1d9` | `0261b61f6a1ea487c07144b602738a3e22d9e39ab7cdc9b9f712db30833d8a23` |

Run `python3 -B tools/suite_audit_diagnosis.py` from that checkout with Python 3.14 and NumPy to [verify the saved results](../../tools/suite_audit_diagnosis.py) and print the preference breakdown and paired gaps. Do not relaunch the single-use jobs. The replay's `games.npz` uses pair, policy (full, contact, outside), leg and field (payoff, luck, turns) axes. The continuation's `differences.npy` follows `changes.jsonl` order, original then eight additional streams, raw then adjusted.

Keep both `roots.bin` files for exclusions only. Each record is 26 signed bytes in mover orientation with unsigned bar counts, followed by two die bytes. Repeated positions may share a record. Expand every legal successor for the recorded roll and canonicalize both orientations before comparing with a future bank. Block the opened games, roll streams, afterstates and repetitions across the suite. Never use these scores for fitting, selecting a checkpoint or claiming fresh evidence.
