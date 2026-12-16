# Stage 12.5 contact training

The [NeonDojo experiment](https://github.com/HendrikReh/neondojo/blob/main/docs/development/stage125.md) tests the combination of Stage 12.4 contact weights and the Stage 12.3 Snake selector. This trainer starts from the [sealed Stage 12.4 checkpoint](STAGE124.md) and fits a separate trial for racing against racing with contact and priming against priming. The other contact categories keep the Stage 12.4 evaluation. No XG or TachiAI grades enter training.

## Reproduce the fit

Use the same MLX, NumPy and PyTorch environment as Stage 12.4. Set `DATA` to the new NeonDojo experiment directory. The input directory contains only development records and the manifest from `stage125_expert.py`. Use a fresh output directory and keep the original checkpoint, binary export and metadata together.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python tools/stage125_contact.py "$DATA/development" runs/stage124 runs/stage125
```

The previous training and validation game ranges stay separate. The model sees at most four training moves, including its original choice. Target scores use the Stage 12.4 bounded correction with 648 paired Stage 11R trials per reviewed move, ten half-moves and variance reduction. The original five GNUbg probabilities remain the calibration targets. The trainer checks the parent digests, split identities, game ranges, rollout settings and 320 distinct seeds. It updates the same last two hidden layers and output head as Stage 12.4.

The six epochs of each independent shuffle start from the same frozen network. Select by minimum pooled validation PR and then probability drift. The NeonDojo harness verifies the native choices and applies a strict per-category validation improvement rule before it opens the independent test. A training improvement alone cannot activate a new route.

## Direct paired check

This separate raw-model comparison plays each model on every turn, including races. The application experiment applies the new weight file only on selected roots. Run after building the NEON backend in the current checkout.

```sh
bash c_api/build.sh neon
.venv/bin/python experiments/head_to_head/variance.py --backend neon --game-mode cubeless-money \
    --side1 runs/stage125/selected.pt --side2 runs/stage124/selected.pt \
    --reference best_models/cubeless_prob5_512_512_256_256.pt \
    --single-pass --pairs 5000 --workers 5 --chunk-pairs 50 --seed 12587903 \
    --out runs/stage125/h2h.npz
```

## December 16, 2026 run

The training set held 6,560 decisions and 25,512 alternatives, with 1,271 alternatives receiving rollout estimates. The other 1,376 validation decisions included all 33,199 legal moves. All baseline validation picks matched the native engine.

| Seed | Best validation PR |
| --- | ---: |
| 1256709 | 1.16090 |
| 1256719 | 1.16296 |
| 1256729 | 1.16913 |

Epoch 3 of seed 1256709 won the checkpoint comparison. The retained training lists improved from 0.86472 to 0.83919 PR. Pooled validation worsened from 1.13410 to 1.16090. Only priming against priming improved, on one changed decision. This is weak evidence for generalization. Across the 19,125 independent decisions from 512 games, the locked selection left every Stage 12.4 choice unchanged.

The experimental checkpoint has SHA-256 `22a87f3131a8fb0dccdff374f8df376e98e8c5edb49768e2306d2eeb36a728aa` and the exported binary `86651a83a322af9fbdc67a7c44701dab3bd6717f587cc592bfc9fd122d626738`. The shared asset pins remain unchanged.

The raw trial scored +5.60 mEq per game before luck adjustment and −0.118 mEq per game afterward [−0.598, +0.363] across 5,000 pairs against the 12.4 raw network. Recomputing the 5,000 pair means reproduced the standard error of 0.245 mEq. All three checkpoint digests matched, the luck z-score was 1.86 and the largest absolute payoff was three points. This falls short of the [Prob5 advancement threshold](../../docs/evaluation-and-gates.md) of +1.5 mEq per game. No second tier was run.
