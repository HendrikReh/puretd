# Stage 12.4 contact distillation

Use the [independent NeonDojo protocol](https://github.com/HendrikReh/neondojo/blob/main/docs/development/stage124.md) to create the development directory. Keep the two reference engines separate. GNUbg supplies the main expert scores. TachiAI grades an independent sample, and its weights and evaluations stay out of training. All artifacts stay in ignored directories.

## Training on the M4 Pro

Set `DATA` to the absolute path of the new NeonDojo experiment directory. Run from PureTD using its Python with NumPy, PyTorch and MLX.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python tools/stage124_distill.py "$DATA/development" runs/stage124
```

The parent is the pinned 5L-Wide Prob5 network. For training, retain the four best moves according to GNUbg or all if fewer. Keep the parent's choice in place of the fourth move when necessary. Recompute the five probabilities of each afterstate from the next roller's perspective at GNUbg native 2-ply. Verify their nesting and the sign against the original mover equity. On 256 sampled training errors of 5 to below 80 mEq, refine the ranking with Stage 11R cubeless rollouts, 324 trials and eight half-moves. Limit the adjustment to 20% of a difference clipped at ±25 mEq. The expert probabilities stay unchanged.

Cache the first three hidden layers. Train the last two layers and the output on Metal with MLX Adam, learning rate 0.000004, batch size 256 and norm clipping at 1. Use one softmax distribution over legal alternatives in each training list at temperature 0.020, masking padding. Give the ranking loss weights of 1.5 for parent errors of 5 to below 20 mEq and 2 for 20 to below 80 mEq. All other examples keep unit weight. Add probability cross-entropy against the expert and a penalty for deviation from the parent on the same afterstates. This retains ordinary, correctly played examples.

The three seeds (1246709, 1246719, 1246729) shuffle the same data in separate four-epoch runs from the original parent. Each epoch is scored on all legal validation alternatives. Choose minimum validation PR, breaking ties by the smallest change in the five probabilities. Keep `fit.json`, `selected.pt` and `selected.bin` together. NeonDojo replays the export in Rust and records the hashes before opening the test comparison.

## Direct paired games

Run separately from latency measurements. Build the C backend inside the current worktree. The network plays every decision in this check. NeonDojo uses it only on ordinary contact roots.

```sh
bash c_api/build.sh neon
.venv/bin/python experiments/head_to_head/variance.py --backend neon --game-mode cubeless-money \
    --side1 runs/stage124/selected.pt \
    --side2 best_models/experimental/cubeless_prob5_768_768_512_256_256.pt \
    --reference best_models/cubeless_prob5_512_512_256_256.pt \
    --single-pass --pairs 5000 --workers 9 --chunk-pairs 50 --seed 12487903 \
    --out runs/stage124/h2h.npz
```

Check the checkpoint digests, luck centering, tails and adjusted mEq per game. The [Tier 1 screen](../../docs/evaluation-and-gates.md) requires at least +1.5 mEq per game with a positive lower bound. Only a passing candidate proceeds to 25,000 new pairs under a fresh seed. Verify the app's separate 1-ply checker PR and remaining gates before adopting any new weights.

## December 15, 2026 run

The training bank held 57,301 decisions and 221,576 afterstates. Twenty-eight probability vectors required a correction at the edge of the unit interval. The largest adjustment was 7.46 × 10⁻⁹ or less. The bank retains each original vector. Both original and corrected values must reconstruct the GNUbg mover equity within 10⁻⁶. The 256 training decisions selected for additional rollouts covered 1,014 alternatives.

| Shuffle seed | Lowest validation PR | Epoch |
| --- | ---: | ---: |
| 1246709 | 0.74445 | 4 |
| 1246719 | 0.74406 | 4 |
| 1246729 | 0.74388 | 3 |

The native scorer confirmed 0.74388 against the parent's 0.77682 on 11,642 validation decisions. PyTorch and Rust chose different moves on a single tied parent position with zero difference in referee equity. The selected checkpoint has SHA-256 `9feb96a42d3825c0a9bc1e19702920e138c2a6ef8fbeef0a1e8bf59ace178a65`. Its BGNV export has SHA-256 `3dec1d445c2b9a327c185e42c5b809fc8b94f046b0e685ff01428efb621facd7`.

On 110,735 new decisions the raw NeonGammon candidate scored 0.6553 versus 0.6645 for the parent with GNUbg. The 8,192-decision TachiAI control gave 1.2747 versus 1.3099. See [the full comparison](https://github.com/HendrikReh/neondojo/blob/main/docs/development/stage124.md#independent-results-on-december-15-2026) for the different reference methods and paired intervals.

With 5,000 independent pairs (10,000 cubeless games, seed 12487903), the candidate earned +7.30 mEq per game before correction and **+0.13 mEq per game** after luck correction (95% interval −0.71 to +0.98). The whole adjusted interval falls below +1.5 mEq per game. The run stopped after Tier 1. Stage 11R remains the NeonDojo default.

The side and reference hashes matched. The paired luck correction had a z-score of 1.33. The maximum absolute raw payoff was 3 points and the maximum absolute adjusted payoff was 0.563. Recomputing the adjusted statistics directly from the 5,000 saved pairs reproduced the mean and standard error (0.431 mEq per game).
