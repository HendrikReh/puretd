# NeonGammonSuite training roadmap and experiment register

PureTD, [NeonGammon](https://github.com/HendrikReh/neongammon) and [NeonDojo](https://github.com/HendrikReh/neondojo) share this register. Use it to choose work, then check the [Mac reservation](#reserve-the-mac) for runs in progress and recent decisions. Update priorities and reviewed outcomes here once. The [Grandmaster roadmap](../../docs/grandmaster-roadmap.md) supplies training recipes. This register sets the order for suite work.

**Baseline.** Keep Stage 11R as the production reference and default. Compare against the original opt-in Stage 12 with the [pinned 5L-Wide exports](https://github.com/HendrikReh/neondojo/blob/main/tools/puretd/assets.sha256) and original Snake specialist. Standalone PureTD, the NeonGammon wheel and NeonDojo have separate release decisions. Keep experimental checkpoints outside packaged assets.

**Game partitions.** Before generating labels, freeze source games and their legal successors with the [version 1 contract](game-partitions-v1.md). Check the [synthetic interchange fixture](synthetic-games-v1.json) and follow the [bank preparation and coverage guide](../../docs/training-guide.md#8-fast-position-collection--mlx-distillation). Existing banks without game identities can provide diagnostics only.

## Work in priority order

| ID | Lead | Decision and next step |
| --- | --- | --- |
| P0 centered-cube | NeonDojo with PureTD | Keep `stage12-cash` opt-in at 1 ply. [Timing tests](#timing-the-first-cash) favor cashing on average. [Whole-game strength](#whole-game-strength) against the 2-ply mix remains uncertain. |
| P0 scoring | NeonDojo | Throughout the work, check eligibility, played and best move depth, PR convention and aggregation. Keep standalone play and analysis working without GNUbg. |
| P0 latency | NeonDojo | [Grouped evaluation](#four-ply-checker-latency) merged in [NeonDojo #769](https://github.com/HendrikReh/neondojo/pull/769). Keep double threes as a regression case. |
| P1 data | PureTD with both consumers | [Contact 01](#shared-contact-games) is spent. Keep [Contact 02](suite-contact-run-02.md#whole-game-split-audit) closed. Keep the 58,528 [Contact 03](suite-contact-run-03.md#whole-game-splits) and 58,571 [Contact 04](suite-contact-run-04.md#whole-game-splits) test choices sealed. |
| P1 contact | PureTD | [Contact 04 stopped in development](suite-contact-games-04.md). Keep the original parent active. Use the archived development games for diagnosis before another experiment. Keep Contact 03 and 04 independent streams sealed. |
| P2 snake | NeonGammon with NeonDojo | Keep narrow routing offline. Check prime holders with the opponent on the bar and transfer to search before considering a new specialist. |
| P2 money | PureTD | Open a separate cubeful pilot only for a confirmed residual model error after the P0 checks. |
| P3 transfer | NeonDojo with both engines | Test search, rollouts, difficulty and idle latency. Record a separate adoption decision for each consumer. |

### Decisions already made

**December 21, 2026. Continue local coaching evaluation.** In `neonjudge-vev-01`, OpenAI Judge #16 (GPT-6.2-sol medium) accepted 13/18 Gemma 4 31B explanations without thinking and 16/18 with a 1,536-token budget. Mean response times were 34.6 and 79.4 seconds. Gemma 4 26B-A4B reached 8/18 at 1,536 tokens in 32.9 seconds. All 144 final answers passed the deterministic checks. The eight runs reused 18 positions. Verify on fresh games before changing defaults. See NeonJudge session #18 and NeonDojo's local `local-data/neonjudge-vev-01/report.md`.

**December 18, 2026. Contact 04 stopped after 30,000 development games.** On [5,000 common swapped-seat pairs per candidate](suite-contact-games-04.md), Broad scored +0.150 adjusted mEq/game against the parent, Softened +0.106 and Guarded +0.156. Guarded minus Softened was +0.050 [95% interval −0.246 to +0.346]. All three upper limits against the parent fell below the +1.5 threshold. No second receipt, independent games or checker evaluations followed.

**December 18, 2026. Contact 04 fits completed.** The [fourth-epoch exports](suite-contact-fit-04.md#training-and-verification) reproduced all validation picks. On 8,192 GNUbg development choices the parent scored 0.80622 checker PR, Broad 0.79193, Softened 0.78900 and Guarded 0.79117. Guarded minus Softened was +0.00217 PR [95% interval −0.00469 to +0.01022]. All six paired intervals include zero. The fit reservation closed with `continue`. Both game schedules passed preflight. No games have run.

**December 17, 2026. Contact 04 review passed.** The [fresh split and paired review](suite-contact-run-04.md) covered 12,288 games with zero retained overlaps. GNUbg native 2-ply graded 1,566,204 development plays. On 5,929 training decisions with 379,456 paired trials, Guarded reduced mean log loss by 0.019634 nats against Softened and 0.069017 against Broad. Both paired 95% intervals exclude zero. All three reservations closed with `continue`. The ranking targets are frozen. No candidate has trained or played.

**December 17, 2026. Contact 03 diagnosis complete.** The [replay and paired continuations](suite-contact-diagnosis-03.md) reproduced every archived pair. Most lost equity came from ordinary contact. Eight additional paired streams per change estimated −0.203 mEq/game for Broad and +0.013 for Targeted, both consistent with zero. Both lost equity in racing positions with contact (slot 1). The [training review](suite-contact-04.md#evidence-for-the-target) suggests testing negative continuations against a softer teacher. Both candidates stay stopped. No new training has started.

**December 17, 2026. Contact 03 stopped after 20,000 development games.** In [5,000 common swapped-seat pairs per arm](suite-contact-games-03.md), broad scored −0.473 adjusted mEq/game against the parent and targeted scored −1.069. Targeted minus broad was −0.596 [95% interval −1.281 to +0.089]. Neither arm reached +1.5. Both reservations closed. No independent games or sealed checker evaluations ran.

**December 17, 2026. Contact 03 fits completed.** The [fourth-epoch exports](suite-contact-fit-03.md#training-and-verification) reproduced all validation picks. On 8,192 GNUbg development choices the parent scored 0.83903 checker PR, broad 0.83579 and targeted 0.86264. Targeted minus broad was +0.02686 PR [95% interval +0.00650 to +0.04839]. Keep both prespecified exports for comparison.

**December 17, 2026. Contact 03 review passed.** The [fresh split and paired review](suite-contact-run-03.md) covered 12,288 games with zero retained overlaps. GNUbg native 2-ply graded 1,574,003 development plays. Of 5,931 training comparisons across 379,584 pairs, 1,141 qualified. The 15% share needs 8.616 units per confirmed choice, below the 9.6 limit. All three reservations closed with `continue`.

**December 17, 2026. Contact 02 stopped before fitting.** GNUbg native 2-ply graded all 1,565,743 development plays. [Paired parent play](suite-contact-run-02.md#development-results) confirmed 797 of 4,096 training choices, below the required 1,024. The proposed 15% share would have exceeded the individual weight limit. Neither arm trained. No checker test or strength comparison ran. Keep the original Prob5 model and Stage 11R default.

**December 17, 2026. Contact 02 splits verified.** [The new bank](suite-contact-splits-02.json) contains 65,536 training, 8,192 validation and 60,436 sealed decisions. The independent audit found zero protected or cross-partition overlaps after resolving a [last-checker discrepancy](suite-contact-run-02.md#last-checker-discrepancy). Reserve all 12,288 source games and their successors. Development labels use only the first two files.

**December 17, 2026. Contact diagnosis completed.** [The replay and paired continuations](suite-contact-diagnosis-01.md) reconstructed the original scores. Restricting the candidates to ordinary contact still missed the gate. Across eight additional paired continuations per change, gains and regressions largely canceled. Adjusted estimates were −0.038 [−0.407, +0.331] mEq/game for broad and −0.055 [−0.425, +0.314] for targeted. The three diagnostic reservations closed with `stop`. These are retrospective estimates on the original positions. Keep the parent and current routing.

**December 17, 2026. Sealed comparison and direct games completed.** [The frozen evaluation](suite-contact-evaluation-01.md) found a targeted-minus-broad difference of +0.00024 PR [−0.00237, +0.00290] on 59,105 GNUbg decisions. The independent TachiAI control did not resolve either candidate's advantage over the parent. Across 5,000 dice pairs per arm, adjusted gains were −0.372 [−1.234, +0.490] mEq/game for broad and −0.202 [−1.067, +0.663] for targeted. Both stop. Keep the parent and the Stage 11R default. The private reports and their digests are in the [audit trail](suite-contact-evaluation-01.md#audit-trail).

**December 17, 2026. Both contact fits completed.** The [paired experiment](suite-contact-01.md#development-results) selected seed 1306709, epoch 4 for each arm. On the 12,888 development validation decisions the parent scored 0.869271 checker PR, broad 0.830347 and targeted 0.826978. Both exported binaries matched the scored candidates. Carry both forward. The small targeted advantage needs a paired test on unseen games. No model or routing change is authorized by selection.

**December 17, 2026. Shared development labels passed.** The `suite-contact-labels-01` run took 5,137.77 seconds. GNUbg native 2-ply graded 1,964,923 plays and six plays received exact outcomes. Both arms use the same 79,503 trainable decisions, 307,108 shortlisted plays and 12,888 validation decisions with 275,832 legal alternatives. The paired driver reconstructed the bank, reviews and weights and reproduced every parent pick on validation. The sealed evaluation remains separate.

| Target slot | Eligible | Reviewed | Confirmed |
| --- | ---: | ---: | ---: |
| 8 attacking vs anchoring | 949 | 512 | 237 |
| 13 anchoring vs racing | 711 | 512 | 202 |
| 1 racing vs racing with contact | 949 | 512 | 195 |
| Total | 2,609 | 1,536 | 634 |

Each arm has 79,503 total ranking weight. The targeted arm doubles the relative weight of those 634 decisions. See the [paired review rule](suite-contact-01.md#which-errors-receive-extra-weight). The private report is `logs/suite-contact-labels-01/report.json` with SHA-256 `d279fbc43a7199a5e3e7d74c58c6430f7a27b37ddcfcacb15b0e1725b9f1fcc4`. Its manifest SHA-256 is `ce3d9de28014ede211e46035877bfa41669491ea060787c300ba4cc096c5c9b4`.

[12.4](../grandmaster/STAGE124.md) and [12.5](../grandmaster/STAGE125.md) stopped after screening. Luck-adjusted gains were +0.13 mEq/game against the original parent and −0.118 against 12.4 respectively. The [final Stage 12.6 report](https://github.com/HendrikReh/neondojo/blob/e5b4fc70fa088e01960d58384db2d098d35e8d2a/docs/development/stage126.md) supports keeping the original Stage 12 exports and Stage 11R default. Signed PR differences below are candidate minus baseline. Negative favors the candidate. Intervals are 95%.

- **Contact.** XG graded all 1,280 exported decisions. Across 19,125 turns including agreements, 12.5 lost +0.0201 PR [+0.0064, +0.0351] against Stage 12. The two newer contact policies agreed throughout. Keep their results for comparison and exclusions.
- **Checker strength.** On 38,343 eligible decisions in 1,024 fresh games, Stage 12.6 matched Stage 12 on every move and scored 0.6621 PR [0.6313, 0.6933] against GNUbg 2-ply. On the same 2,048 sampled decisions GNUbg gave 0.7142 and TachiAI gave 1.3051. The target depends on the referee.
- **Snake.** The rule uses Prob5 only on Snake roots with the opponent alone on the bar. All 278 long cubeless TachiAI comparisons finished. Across 200 synthetic bar roots the difference was −21.56 PR [−25.32, −17.88]. On 200 prime holders it was +0.65 [−0.75, +2.30], versus +6.19 [+1.77, +10.51] for the older broad selector. The separate 500,000-game Stage 11R screen found six non-forced Snake choices, all with empty bars. Neither natural sample establishes a gain.
- **Speed.** Original Stage 12 took a median 4.180 s at 4 ply on 16 game roots with four threads. Double threes on `cN8OAFBsm6kAIg` took 75.579 s and 37.424 s on repeat with 213 legal plays. The [paired follow-up](#four-ply-checker-latency) reproduced the long search.

### Centered cube pilot

**Decision on 2026-12-16 for `centered-cube-126-01` — continue offline.** The rule changes a Stage 12 no-double into a double only when it predicts a pass on a centered one-cube in uncapped Jacoby money play without beavers. The pilot covers ordinary contact at raw 1-ply. It leaves the receiver's choice, owned redoubles and all other rules alone.

The initial 1,024 games identified the issue. The frozen replay used **512 additional games**, one hypothetical centered offer per game. GNUbg 2-ply and 3-ply both found 46 improvements, 28 ties and zero losses among 74 changes. At 3-ply Stage 12 went from 2.9552 to 0.1405 PR, compared with Stage 11R at 0.4634. The difference from Stage 11R was −0.3230 [−0.8234, +0.0316]. Both depths used the same referee family.

With the same pinned weights, Stage 12 returned 74 centered no-double values above +1 and 28 below −1. The NeonDojo PureTD adapter bounds these values and [PureTD's native rule](../../rust/puretd-search/src/expectimax/types.rs) cashes a predicted pass even at +1. Clamping alone leaves a tie under Stage 12's strict comparison. The corrected offers matched all 512 PureTD 0-ply choices. All 512 owned controls and all responses agreed. Investigate decision handling before fitting money weights.

Independent TachiAI 1-ply cubeful rollouts used 1,296 pairs of full games per changed root. Cash scored better on 43, tied on 28 and worse on three. Including the other 438 agreements at zero, paired offer PR changed by **−2.7496 [−3.9711, −1.6856]**. This changes the referee while reusing the hypothetical roots. Keep the three regressions and report the paired difference only. No app, profile, search or weight change is approved by this result.

### Live cube histories

**December 16, 2026. Continue offline.** Run `centered-cube-126-02` generated 512 new GNUbg native cubeful 1-ply money games with Jacoby and no beavers. The replay checked ownership and eligibility on 21,162 turns. After excluding overlaps with known boards and checking successors across all possible rolls, 4,289 centered ordinary contact offers remained in 474 games.

The frozen correction changed 40 missed doubles. All 4,289 decisions then matched both standalone and pinned PureTD at native 0-ply. None of the 674 played responses or 6,908 owned offers changed. TachiAI 1-ply played 1,296 pairs of full cubeful games on every one of 134 offer disagreements. Including agreements, corrected minus original Stage 12 offer PR was **−0.429 [−0.607, −0.265]**, and corrected minus Stage 11R was **−0.292 [−0.468, −0.124]**. The intervals resample games at fixed rollout means. Of 40 changes, 36 improved, one tied and three scored worse. The separate `centered-cube-126-03` repeat used 25,920 fresh pairs per adverse root. Two reversed direction. One remained uncertain at +14.70 mEq [−7.25, +36.34]. Keep it for regression checks.

Bounding the no-double estimate alone left 40 ties at +1. Original Stage 12 doubled on 38 of the selected roots at 2 ply and 37 at 3 ply. The [NeonDojo study](https://github.com/HendrikReh/neondojo/blob/19a4dab476890926c9d74e641020e8451b2c51d4/docs/development/stage12-centered.md#games-with-live-doubling) describes the live histories. The [opt-in profile](https://github.com/HendrikReh/neondojo/pull/760) resolves the 1-ply offer tie in play and analysis while retaining zero loss for either choice.

### Whole-game strength

**December 16, 2026. Keep Stage 11R as default.** Compare `stage12-cash` to original `stage12` on complete uncapped Jacoby games without beavers. Each pair uses the same opponent, seat and dice. Positive values below are extra points per 1,000 games. The 95% intervals resample paired dice streams 10,000 times within opponent groups, keeping both seats together.

- `centered-cube-126-05` gained +4.82 [−0.31, +10.01] in 16,384 pairs against an equal mix of Stage 11R and original Stage 12 at 1 ply. Against Stage 12 at 2 ply, 512 pairs yielded +13.67 [−11.72, +41.02]. Both estimates are uncertain.
- The separate fixed confirmation `centered-cube-126-06` used 65,536 new pairs with identical profiles. The 1-ply correction gained **+4.21 [+1.56, +6.99]** against the same mix. It gained +6.65 [+2.38, +10.96] against Stage 11R and +1.77 [−1.59, +5.16] against original Stage 12 alone. Keep both runs separate.
- On 64 affected offers in 05, independent TachiAI full games favored doubling on 54, tied on two and favored waiting on eight. Just one of 64 offers sampled independently of the action changed. Both app profiles returned identical actions and equities at 2 and 3 ply on those 128 positions plus three regressions, and at 4 ply on a subset of 24 plus the three regressions. All 32 paired 2-ply control games had identical histories.

Run `centered-cube-126-07` played 78,080 fresh pairs. Both profiles stayed at 1 ply. TachiAI v6_192_nf previously served as a rollout referee and now played the opposing side. The primary comparison gained **+8.44 [+5.51, +11.38]** against TachiAI at 1 ply in 65,536 pairs.

| Deeper opponent | Pairs | Extra doubles | Takes | Gain per 1,000 games | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| TachiAI at 2 ply | 8,192 | 422 | 61 | +10.74 | +2.20 to +19.65 |
| Stage 12 at 2 ply | 4,096 | 209 | 1 | −4.64 | −16.11 to +6.84 |
| TachiAI at 3 ply | 256 | 12 | 0 | +23.44 | −11.72 to +78.12 |

Equal weighting of the two 2-ply opponents gave **+3.05 [−4.15, +10.25]**. Against 2-ply Stage 12, cashing recovered 72 points on avoided losses and surrendered 91 on larger wins. The correction won 19 more games but earned 19 fewer points. Treat the deeper comparisons as descriptive. Only four pairs at 3 ply changed score.

NeonDojo stores the plans, reports and frozen test data in `local-data/centered-cube-126-05/`, `local-data/centered-cube-126-06/` and `local-data/centered-cube-126-07/`. Exclude those games and successors from training and selection. These game points measure a policy change with fixed weights. Continue to score raw checker PR, cube offer PR and network promotion gates separately.

### Timing the first cash

The development study `centered-cube-126-08` found **no systematic cost to cashing** in the positions tested. It used 2,048 new pairs against 2-ply Stage 12. The 1-ply correction offered 90 additional doubles, of which 88 were passed. NeonDojo screened for overlap with earlier positions and successors and selected 64 offers from distinct streams without using the final score.

Measure extra points **per selected offer** from waiting relative to cashing for one point. Each position supplied 72 balanced continuations per policy. The 95% intervals resample complete positions. Keep this analysis separate from whole-game strength and raw checker PR.

- Waiting one turn and returning to `stage12-cash` cost 0.0688 points per offer [0.0241, 0.1155]. Waiting recovered 1,148 points on 724 plays and gave up 1,465 on 399 plays. The remaining 3,485 tied.
- Continuing with original Stage 12 cost 0.1172 [0.0640, 0.1695]. The separate TachiAI 1-ply rollout comparison favored offering by 0.0804 [0.0633, 0.0983] over waiting.
- A 2-ply check would defer only two offers. Both averaged one point after a delay. Keep the existing eligibility conditions and the unchanged behavior at greater depths.

**Decision on December 16, 2026. Close the timing investigation.** Waiting led in both 36-roll blocks and the TachiAI check at just two of the 64 positions. In `centered-cube-126-09` each of those two positions received 2,592 fresh continuations per policy. Neither reproduced a gain. One remained uncertain and the other favored cashing, using 97.5% intervals for the two comparisons. TachiAI also favored cashing in 46,656 new paired rollouts at each position. Keep `stage12-cash` opt-in at 1 ply.

### Four-ply checker latency

On December 16, 2026 NeonDojo profiled the original opt-in Stage 12 on the idle M4 Pro with four threads. Keep the candidate that groups distinct boards at the last checker decision and batches probability evaluations after resolving ties. Leave Stage 11R as the default. The 1-ply cash rule, network exports and standalone PureTD are unchanged.

- In 32 distinct ordinary games, total 4-ply checker time fell from 182.200 to 166.896 s, a reduction of 8.40% [6.67%, 9.82%]. Excluding double threes leaves 7.72% [6.39%, 9.28%]. Intervals resample paired game positions 10,000 times. Eight Snake controls and the cube timings showed no clear speed change.
- All 1,115 ranked plays and all 40 cube results matched bit for bit in uncapped centered Jacoby play without beavers. Three fresh-process repeats of double threes moved from 37.313–38.434 to 33.400–34.371 s. Only one pair enters the aggregate. Peak process memory rose from 92.19 to 98.70 MiB.
- NeonDojo archived the interrupted first attempt in `local-data/stage12-latency-01/` and the completed run in `local-data/stage12-latency-02/report.md` (SHA-256 `2e777ee0af3b9b3e5f82c3cbd08a75ed7efd4d23c3843ec0bd1210106d708660`). Reuse the frozen cases only for performance and regression checks. Check more high-branching rolls and sustained analysis before drawing conclusions about worst-case latency.

### Shared contact games

**December 16, 2026. Data audit passed.** The [shared receipt](suite-contact-splits-01.json) pins the unlabelled bank for both contact arms. No teacher, training or strength evaluation ran. NeonDojo generated 7,808 complete Stage 11R raw 1-ply games without cube or bearoff lookup. Each game uses seed 13,100,000,000 plus its index.

| Partition | Game indices, inclusive | Raw turns | Retained decisions | Legal alternatives |
| --- | --- | ---: | ---: | ---: |
| Sealed test | 0–3,071 | 171,789 | 59,105 | 1,266,755 |
| Validation | 3,072–3,711 | 36,368 | 12,888 | 275,832 |
| Training | 3,712–7,807 | 227,515 | 79,505 | 1,689,097 |

Reserve every raw turn of the higher-priority games in table order, even a discarded turn. Each retained decision has an ordinary contact root, two or more legal plays and a unique root within its partition. Compare the root and all legal successors in both orientations. The audit regenerated every legal set and route with the archived checker executable. It found **zero protected or cross-partition overlaps** in the retained rows.

The three target categories account for 22,920 training and 3,808 validation decisions. Anchoring vs anchoring has just 17 training examples and three validation examples. Avoid using its separate result to select a checkpoint. These are counts of the frozen files. Historical self-play without position records cannot be checked.

The inherited archive, independent Snake roots, PureTD and NeonGammon pilot banks, local regression records, 500,000-game frequency screen and 81,296 paired dice streams all contribute exclusions. Pre-roll checks cover all 21 rolls. The two legacy collections each had a board with no checkers on either side. Both are recorded in the audit and have no legal expansion. The intersection of 1,095,043 identities applies only to the 6,556,674 queried identities in this proposal.

For development, use the [read-only protocol check](suite-contact-01.md#read-only-check). For an archival integrity audit, the following command verifies the manifest and hashes all three files, including the sealed test file.

```sh
bank=logs/suite-contact-splits-01/bank
python3 tools/suite_splits.py verify "$bank" afeef3a81125dd7c5e8aadf9440bd2f2b6529d15e077019a927638be4037bb80
```

Give the teacher only `train.jsonl` for fitting and `valid.jsonl` for selection. Keep raw trajectories, the sealed file and independent referees outside that workflow. Record the teacher, parent digest, sampling and weighting rule, seeds, compute budget, model selection metric and stopping rule before reservation. Both arms use the same positions and labels. Keep the parent unchanged.

### Experiments to run

**Centered cube.** NeonDojo completed the cross-family and development timing checks. A future change still needs a frozen policy and new whole games against deeper opponents. Preserve the three adverse roots, saved scoring checks and unchanged controls for matches, beavers, caps, non-Jacoby play, Snake, races and bearoffs.

**Contact.** Preserve the [Contact 04 stop](suite-contact-games-04.md) and [Contact 03 stop](suite-contact-games-03.md). The pre-training target gain and lower validation PR did not yield qualifying strength. Investigate how often Guarded and Softened diverged in the archived development games and how their gains and losses compared with the parent. Keep independent games, checker tests, Stage 11R, original Prob5 exports and routing unchanged.

**December 17, 2026. Completed reservations.** Owner `codex/suite-contact-labels` ran `suite-contact-labels-01` with plan SHA-256 `7111ea08dbddc083fb8ac7152211e5c514ac42e353aa7c972d2608cd7adf66c5`. After verification, `codex/suite-contact-fit` ran `suite-contact-fit-01` with plan SHA-256 `88580ca8b8d604b98253ea29ef57317677d8659a84353888fe5665a245957be3`. Both reservations closed with `continue`. The queue records the absolute report paths. Keep all artifacts in the owning worktree until archived.

The three target categories are attacking vs anchoring, anchoring vs racing, and racing vs racing with contact, mover first. Together they contributed about 27% of the parent's measured loss under each referee on the 12,288 matched 12.4 and 12.5 decisions. Those games inform priorities only. Keep them out of training. Report each category, the rest and overall results against both controls.

**Snake.** On fresh roots compare original Snake, v5 and pinned Prob5 as move selectors, with v4 as an optional control. Run raw checker play first, then 2-ply with the same money rules and cube treatment. Identify the route from the board at the root. Separate positions with only the opponent on the bar, including prime holders, from empty-bar primes and other controls. Report generated stress cases and natural games separately. Preserve the selected network during contact search and check transitions to races and bearoffs.

## Reserve the Mac

Use a current PureTD checkout for coordination. In that checkout set `SUITE_PURETD="$PWD"`, or set it to the absolute path of that checkout from another repository. The PureTD sibling pinned for a NeonDojo build can predate these tools. Leave the build pin alone. The following commands use Python's standard library.

1. Read the register and run `status`. Check the completed reports for the same question, inputs and seeds. Check the [Control Room](../../docs/dashboard.md), XG and running processes for work started outside the register. One heavy training, labeling, head-to-head, rollout or XG job runs at a time on the shared M4 Pro. Reserve latency separately and measure only on an idle Mac, including no competing builds.
2. Write a [run plan](#run-record) in the owning checkout's ignored output directory. Choose a unique run ID based on the work item and an owner identifying the session or branch. Use the same ID in all participating repositories. Reserve once for the job. Launch only after `reserve` succeeds. If busy, continue planning, reviewing or analyzing completed results.
3. After the workers stop, save a report, including failures and interruptions. Use `finish` to record the decision and release the slot. Check `status` for the completed record. Add the reviewed outcome and report reference to [Decisions already made](#decisions-already-made) through the normal repository workflow.

Run these examples from the directory containing the prepared plan and, later, the report. Substitute your run ID and owner.

```sh
queue="$SUITE_PURETD/tools/suite_queue.py"
python3 "$queue" status
python3 "$queue" reserve contact-01 --owner puretd-contact --plan plan.md
```

After the run, use `stop` to retain the baseline, `continue` for more evidence or `propose` for an adoption review.

```sh
python3 "$queue" finish contact-01 --owner puretd-contact --decision stop --report report.md
python3 "$queue" status
```

[The reservation tool](../../tools/suite_queue.py) records UTC times, absolute paths and SHA-256 digests in `~/Library/Application Support/NeonGammonSuite/training.sqlite3`. All worktrees under the same Mac account share one slot. The tool coordinates participating sessions. It does not start, monitor or stop jobs. Dashboard and manual jobs use the same reservation procedure. The [Control Room](../../docs/dashboard.md#reserve-the-shared-mac) checks the active owner, suite run ID and plan digest before launching each heavy job, including queued steps, resumed jobs and automatic evaluations. A reservation persists across interruptions. Check the recorded owner and verify the workers have stopped before closing an abandoned run with an interruption report. Reuse a run ID only to finish its own reservation. Preserve plans and reports when retiring a worktree and record their archive location.

## Run record

Copy this outline into the local plan. Attach existing manifests by path and digest when they already contain the details. Keep the plan immutable after reservation. Record actual settings and deviations in the report.

| When | Record |
| --- | --- |
| Before launch | Work item, unique run ID, owner, hypothesis, decision that could change, compute budget, stopping rule and intended comparisons |
| Inputs | Repository revisions, baseline, checkpoint and export hashes, separate policy and app profile IDs, rules, seeds, teacher and data partitions with manifest and exclusion hashes |
| Evaluation | Referee and version, effective checker and cube depths, perspective, units, sampling, denominators, coverage and uncertainty method |
| Handoff | Actual inputs, results and intervals, regressions, missing evidence, report and artifact locations, decision, reason and next owner |

## Data catalogue

Reserve entire games for training, validation or final testing. Keep all rolls of one source position together. Check roots and every legal successor in both orientations against prior banks and protected sets across all three projects. Record gaps in historical self-play coverage. Preserve score, cube, dice and rule context separately from board identity. Choose weights and routing on development and validation data, then lock the exports and policy before opening the test.

| Protected collection | Local reference | Allowed use |
| --- | --- | --- |
| [Shared contact games](suite-contact-splits-01.json) | PureTD `logs/suite-contact-splits-01/bank/manifest.json` and NeonDojo `local-data/suite-contact-splits-01/report.md` | Test opened for Contact 01. Reserve all 7,808 raw games and successors against later banks. |
| [Contact 02](suite-contact-splits-02.json) | PureTD `logs/suite-contact-splits-02-retry2/bank/manifest.json` | Reserve every raw turn, both orientations and all legal successors. Only the exclusion builder can inspect held-out trajectories before the test gate. |
| [Contact 02 continuations](suite-contact-results-02.json) | PureTD `logs/suite-contact-review-02/roots.bin` | Exclude all 15,949,937 board-roll records, both orientations and every legal successor. Reuse for auditing only. |
| [Contact 04](suite-contact-results-04.json) | PureTD `logs/suite-contact-splits-04/bank/manifest.json` and `logs/suite-contact-splits-04/queries.bin` | Protect all 10,358,717 raw identities. Use only development partitions for this experiment. |
| [Contact 04 continuations](suite-contact-run-04.md#frozen-inputs-and-exclusions) | PureTD `logs/suite-contact-review-04/roots.bin` and `logs/suite-contact-review-04/training/manifest.json` | Protect all 23,264,227 board-roll records, both orientations and every legal successor. Only block A may affect the frozen targets. |
| [Contact 04 development games](suite-contact-games-04.md#reservations-and-exclusions) | PureTD `logs/suite-contact-development-{broad,softened,guarded}-04/pairs.npz` and `pairs.json` | Reserve seed 13487903, IDs 0–4,999 and both seats for all three candidates. Replay for exclusions before generating another training bank. |
| [Contact 03](suite-contact-results-03.json) | PureTD `logs/suite-contact-splits-03/bank/manifest.json` and `logs/suite-contact-splits-03/queries.bin` | Use the two development partitions for this experiment only. Reserve all 10,395,626 raw identities against future banks. |
| [Contact 03 continuations](suite-contact-run-03.md#weight-check-and-next-step) | PureTD `logs/suite-contact-review-03/roots.bin` | Protect 23,214,064 board-roll records, both orientations and every legal successor. Only confirmed decision IDs from the review may affect the fit. |
| [Contact 03 development games](suite-contact-games-03.md#reservations-and-exclusions) | PureTD `logs/suite-contact-development-{broad,targeted}-03/pairs.npz` and `pairs.json` | Reserve seed 13387903, pair IDs 0–4,999, both seats and arms. Replay verified against both archives. |
| [Contact 03 replay and continuations](suite-contact-diagnosis-03.md#reproduction-and-exclusions) | PureTD `logs/suite-contact-{replay,continuation}-03/roots.bin` | Exclude all 373,231 replay and 1,796,384 continuation records. Expand each roll through every legal successor and both orientations. |
| [Contact 01 direct games and diagnosis](suite-contact-diagnosis-01.md#audit-trail) | PureTD `logs/suite-contact-{replay,continuation}-01/roots.bin` and `logs/suite-contact-diagnosis-01/` | Exclude all original and repeated streams, both orientations and every legal successor. Reuse for auditing only. |
| Earlier games and specialists through 12.3 | [12.4 exclusion archive](https://github.com/HendrikReh/neondojo/blob/v2.12.0/tools/neongammon/stage124_prepare.py) with `reserved/history.json` and `reserved/blocked.bin` | Verify inherited exclusions before adding new games |
| [12.4 games](https://github.com/HendrikReh/neondojo/blob/main/docs/development/stage124.md) | `splits/test.jsonl`, digest in `evaluation/results.json` | Historical comparisons and exclusions |
| [12.5 games and XG](https://github.com/HendrikReh/neondojo/blob/main/docs/development/stage125.md) | `test/manifest.json`, `xg/results.json` | Historical paired differences and exclusions |
| 12.6 archive | NeonDojo `local-data/stage12.6-2026-12-16/` with `games-test/results.json`, `screen/results.json`, `special/results.json`, `special/rollout.jsonl`, `xg.json` and `timings.jsonl` | Historical comparisons and exclusions. Keep natural games, frequency, synthetic stress, XG and timing samples separate. |
| 12.6 cube data | Same archive, `cube-test/results.json`, `money-holdout/cases.json`, `money-holdout-deep/results.json`, `cube-audit.json` | Frozen hypothetical roots. Exclude all source games from new validation and training. |
| Centered cube pilot | NeonDojo `local-data/centered-cube-126-01/` with `plan.md`, `report.md` and `study/results.json` | Regression and reproducibility only. The 74 paired rollout roots are part of the 512-game sample. |
| Live cube histories | NeonDojo `local-data/centered-cube-126-02/` with `histories/manifest.json`, `frozen/manifest.json`, `results.json` and `report.md` | Seal all 512 games, both orientations and legal successors. Game manifest SHA-256 `44f41dac889fc94e6131c4bbc0271e8b6fc42ec9834f449be5acac6289977d24`. Never use for training or model selection. |
| Live cube repeats | NeonDojo `local-data/centered-cube-126-03/` with `report.md`, `blocks.jsonl` and `results.json` | Three selected roots from 02. Do not pool the repeats with the original sample. |
| Cross-family and deeper opponents | NeonDojo `local-data/centered-cube-126-07/` with `inputs.json`, `shards.json`, `results.json` and `report.md` | Test only. Seal all 39,040 streams, both seats, reversed boards and successors. Shard manifest SHA-256 `6104f12c1ac7165ffb7a74286cb3ae13396c8ef7edb88520cdab80b77498daa3`. |
| Centered cash timing | NeonDojo `local-data/centered-cube-126-08/` with `selection.json`, `rollouts.json`, `results.json` and `report.md` | Development only. Exclude all 1,024 streams, both orientations and legal successors from training and qualification. Selection SHA-256 `c772b7f1bec2efab2159fd21df5e365efa548d0e35312cfbac7f23ae4e9e66d6`. |
| Timing repeats | NeonDojo `local-data/centered-cube-126-09/` with `batches.json`, `results.json` and `report.md` | Two selected development positions from 08. Keep the same exclusions. Never pool the initial and repeat trials. Batch manifest SHA-256 `42d9da1a9d634e2985297a0a2a2d2bb94fb9914dac9e53cec0191d3c528389a6`. |
| Snake studies | Frozen 6,000 primary roots and 1,200 additional roots, `freeze.json` | Specialist regression and exclusions |
| Private matches and disputed cube cases | Local NeonDojo regression library and `local-data/recorded-centered-cube-126/report.md` | Replay and scoring checks only. The archived Jacoby sessions reproduced the saved event IDs with no changed offers. Keep them out of training and strength estimates. |

The same NeonDojo SGF replay reproduced all 40 offer changes in the 512 engine games from `centered-cube-126-02`. It checked 6,689 centered decisions and 4,467 owned controls at two against the frozen action sequence. This verifies import and ownership handling on the existing sample. Count the games once.

**Bot and analysis consistency, 2026-12-16.** Continue testing the opt-in NeonDojo `stage12-cash` profile. The 1-ply bot and saved game analysis agreed on 13,919 offers and 674 replies in those same games. All 40 corrections matched the frozen turns. Ten simulated waits on affected turns confirmed that both actions score zero loss, with double/pass preferred. Separate archived sessions agreed and contained no corrections. At one affected position, 2 through 4 ply preserved the original Stage 12 actions and equities. See NeonDojo `local-data/centered-cube-126-04/report.md` for the deterministic replay and [whole-game strength](#whole-game-strength) for the separate paired experiments.

For each new bank add its ID, purpose, source, split manifest digest, exclusions and location to the local record. Add a safe reference here for reusable collections. Keep private games, per-position scores, XG files, credentials, weights and raw banks out of Git. GNUbg can supply offline labels. Keep TachiAI and XG grades outside training and identify any teacher used again as a referee.

## Evaluation and release

- Compare Stage 11R, pinned Prob5, original Stage 12 and the candidate on identical legal choices. Raw NeonGammon 1-ply is PureTD 0-ply without search, cube or bearoff lookup. Name the referee for the 0.6–0.8 checker PR target. Convert next-roller probabilities to the mover's perspective once.
- Absolute raw checker PR is half the mean loss in mEq over decisions with all legal alternatives graded. For paired differences grade the union of selected moves with common dice. Count agreements as zero and disclose missing pairs. Report 95% intervals paired by game or independent specialist root. Keep referees, player PR conventions and cube results separate.
- For cube play, separate offer and response losses. Report money equity per unit of the current cube and match-winning chance in percentage points. Preserve the score, Crawford status, cube value and ownership. Distinguish direct money evaluation from probability conversion.
- Apply [PureTD's promotion gates](../../docs/evaluation-and-gates.md#3-three-tier-promotion-gate-protocol) to shared networks. The first 5,000 dice pairs screen for luck-adjusted gains of at least +1.5 mEq/game for Prob5 or +3.0 for cubeful money. Passing advances evaluation only. Require independent within-group evidence and search transfer for a specialist or routing change.
- Before a default change, run the [NeonDojo checks](https://github.com/HendrikReh/neondojo/blob/main/docs/neongammon-native.md#reproduce-the-stage-12-comparison) on held-out games, backgames, containment, direct money play, matches, rollouts, presets and idle 4-ply latency. Verify packaged assets and profile fingerprints. Keep Stage 11R wheel parity and standalone PureTD certification separate.
