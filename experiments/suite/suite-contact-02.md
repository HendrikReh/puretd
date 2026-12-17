# Contact 02 · Does rollout confirmation improve playing strength?

**Stopped before fitting on December 17, 2026.** PureTD's [paired review](suite-contact-run-02.md#development-results) confirmed 797 changes against a minimum of 1,024. Keep the parent and the checker test sealed. The original proposal follows.

[Contact 01](suite-contact-diagnosis-01.md) changed few decisions and assigned very little extra weight to the confirmed subset. Does giving **15% of the ranking weight** to training moves that earn more points under parent play improve direct cubeless strength over uniform weighting?

Read the [fixed settings](suite-contact-02.json) alongside the [original objective](suite-contact-01.md#which-errors-receive-extra-weight) and [frozen inputs](suite-contact-evaluation-01.json). The Contact 01 drivers are tied to the old banks and receipts. Use the [new workflow](suite-contact-run-02.md#development-workflow) for this pilot. No app, Snake, money, cube or release changes are planned.

## Build the exclusion index first

1. Recover the full [protected catalogue](README.md#data-catalogue), including all 7,808 Contact 01 source games, every earlier evaluation and the replay and continuation root files. Verify the receipts in the [diagnostic audit](suite-contact-diagnosis-01.md#audit-trail) before regenerating the historical intersections for the **new** queries. The previous intersection covers only the old queries. Include both orientations of every root and every legal successor, and all 21 rolls of pre-roll positions. Preserve the existing exception log for invalid historical records and document unrecorded self-play. Stop on a missing archive or unverifiable digest.
2. Check the proposed namespaces and seeds against the three repositories and local reservation history. Reserve games in the table order below. Use raw cubeless play without search or bearoff lookup. Each game uses the base seed 13200000000 plus its index, with both sides using the named generator. Record the dice generator, binaries and rules. Include passes in the trajectories.
3. Protect all raw turns of higher-priority games, even discarded ones. Keep complete, non-forced ordinary contact choices in slots 1–16, with one occurrence per canonical root per partition. Reject a decision if its root or any legal successor overlaps a protected identity in either orientation. Keep all rolls of one source position together. Independently regenerate the legal lists and routes. Require zero retained overlaps, matching counts and a hashed manifest before any labels.
4. For training exclude exact endings. For validation and test use exact terminal results. Select fixed-size subsets by ascending SHA-256 of ASCII `suite-contact-02/{partition}/{game}/{turn}`, with zero-based game and turn, then restore game order. Use `train` and `validation` as partition names. Stop on insufficient coverage. Only the split and exclusion tools see the raw test boards before the evaluation freeze.

| Priority | Whole games | Generator | Retained decisions |
| --- | --- | --- | --- |
| Sealed test | 0–3,071 | Stage 11R at 1 ply | All eligible, at least 32,768 |
| Validation | 3,072–4,095 | Original 5L-Wide Prob5 at native 0-ply | 8,192 |
| Training | 4,096–12,287 | Same parent | 65,536 |

The parent generates development positions to match its playing distribution. Stage 11R supplies the independent checker population. Whole-game tests always play from the opening roll. Audit incidental common positions separately and keep the original game denominator.

## Confirm changes on training games

Use the [Contact 01 GNUbg teacher](suite-contact-01.json) at native 2-ply on **all legal moves** for both development sets. Compare the teacher winner with the original parent's raw choice. In all 16 ordinary contact slots, take up to 4,096 training differences of at least 5 mEq in ascending SHA-256 order of `suite-contact-02/review/{game}/{turn}`. No fixed slot quotas. Never use the earlier evaluation positions, referee grades, individual disagreements or validation decisions as review examples.

For each comparison play 64 paired continuations to terminal or path convergence with the frozen parent on both sides. Use the same remaining dice for both plays, starting with the opponent. Seed Python Random with the little-endian integer from SHA-256 of ASCII `suite-contact-02/rollout/{game}/{turn}/{trial}`, trial 0–63. Use the frozen 4L reference to subtract mover-signed luck on every remaining roll, including passes. Keep these records private and add the trajectories to future exclusions. Recheck each review root and all its legal alternatives against the protected index before confirmation. Never import rollout positions into the fit or consult held-out grades. Count incidental endgame recurrences separately.

Confirm when the teacher move leads by at least 5 mEq on average and by more than twice the sample standard error across the 64 paired differences. These are training weights, with no inference about strength from the selected means. Stop before fitting if fewer than 1,024 decisions qualify. Record coverage, uncertainty, route counts, weight sums and effective sample size.

| Arm | Ranking weights for N = 65,536 decisions, C confirmed |
| --- | --- |
| Broad control | One per decision |
| Targeted | 0.15 × N / C on confirmed decisions and 0.85 × N / (N − C) elsewhere |

Keep GNUbg probabilities, listwise targets, parent drift and all other loss terms identical. Both arms see the same training rows, the same four-play shortlist including the parent when available, the same masks and the same order. Only the ranking multiplier differs. Total ranking weight is N in each arm. No resampling or batch renormalization. The minimum confirmation count caps individual weights at 9.6.

## Fixed compute and selection

Start from the pinned parent in each arm. Freeze the first three hidden layers. Use MLX Adam with bias correction, learning rate 0.000004, gradient norm cap 1, temperature 0.020, BCE coefficient 0.5 and drift coefficient 40. Use the paired PCG64 order from seed 1326709, verified against the little-endian permutation digest in the proposal. Each arm gets four epochs of 256 batches of 256 decisions, **1,024 updates and 262,144 decision visits**. Use **epoch four** for both. One shuffle seed limits conclusions to this matched pilot.

Re-export and reproduce all native validation choices. Record unweighted PR, probability drift, coverage, disagreements and per-slot changes. Report the gross contribution of improvements and regressions separately across all validation choices. Keep slot 1 separate from pure races. Freeze both binaries, their hashes, policy, referee assets, engine revisions, splits, seed schedule and gates before development games. A lower teacher PR cannot select a checkpoint or trigger qualification.

## Decide with games

- **Development screen.** Play 5,000 new swapped-seat dice pairs per arm against the parent on common streams, seed 13287903. Use raw 0-ply cubeless NEON with no bearoff, search or specialist. Apply the [same correction](suite-contact-evaluation-01.md#direct-paired-games) and report raw and adjusted mEq/game and paired 95% intervals. The primary comparison is targeted minus broad against the common parent. Also report each arm against parent. Require complete pairs, bounded outcomes and absolute luck z below 3. If neither arm reaches +1.5 adjusted mEq/game with positive upper confidence limit, stop and leave the checker test sealed.
- **Fresh qualification.** If the development screen passes, freeze a second receipt before opening the test. Evaluate both unchanged arms for the planned comparison. Only development passers can advance. Use fresh Tier 1 seed 13287904 with 5,000 common pairs per arm. Report 1.96 sample standard errors on both sides of each paired mean over the 5,000 original pair IDs. Keep development games separate. Require the [existing Tier 1 gate](../../docs/evaluation-and-gates.md#3-three-tier-promotion-gate-protocol) again. Claim a targeting advantage only if the fresh paired targeted-minus-broad 95% lower limit is positive and targeted passes both screens. A tie supplies no evidence for extra weighting.
- **Checker and independent controls.** Score all retained test decisions with GNUbg native 2-ply and 8,192 by ascending SHA-256 of `suite-contact-02/referee/{game}/{turn}` with TachiAI at BGBlitz 2-ply. Verify identical legal sets and picks. Report each referee separately, GNUbg also on the matched rows, overall, slots 1, 8 and 13, their pool and the rest. Use 500 times mean mover equity loss including agreements. Resample whole games 10,000 times with PCG64 seed 1329101. Investigate any overall independent regression with a positive lower PR bound before escalation. No retries on opened positions.
- **Handoff.** A passing result permits a separate Tier 2 review against the incumbent and external engine, followed by search, cube and consumer checks. Keep Stage 11R as default and retain the original Stage 12 exports until all applicable gates pass.

## Reservations and limits

Use the [shared queue](README.md#reserve-the-mac) one phase at a time. Choose one session owner per run before reserving. Record paths and hashes for every actual input, plan and output. Use distinct IDs such as `suite-contact-splits-02`, `suite-contact-labels-02`, `suite-contact-review-02`, `suite-contact-fit-02` and separate arm and referee IDs for each game or checker phase. After workers stop, close every reservation with its report, including failures.

Allow 180 minutes each for splits and development labels, at most 2,000,000 development plays, 120 minutes for 524,288 review play-outs at most, 30 minutes per fit, 30 minutes per arm per game screen and 180 minutes per final checker referee. Use at most six single-threaded label workers or nine single-threaded game workers. Fit serially with one host thread. Stop on a failed check, missing output, nonfinite statistic, time or work limit. Preserve partial outputs privately. Reconsider the proposal before any new run if the design proves infeasible.
