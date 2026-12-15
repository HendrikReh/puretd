# Stage 12.2 contact training

This experiment fits a private copy of the 5L-Wide Prob5 network for NeonGammon. The app keeps its existing Stage 11R default and versioned Snake profiles. Store all checkpoints under `runs/` and leave `best_models/` and the NeonDojo pins unchanged.

## Inputs

Follow the [independent specialist benchmark and game split in NeonDojo](https://github.com/HendrikReh/neondojo/blob/main/docs/neongammon-native.md#stage-122-contact-experiment) through `stage122_contact.py prepare`. Only the resulting `splits/development` directory is required here. It contains hashes of the benchmark, game archive, development files and pinned parent export. The trainer checks the parent export byte for byte and validates game ranges, legal-set sizes, positions in both orientations, disjoint training and validation boards, and the five eligible contact categories.

## Fit

From the PureTD root on Apple Silicon, set `DATA` to the absolute path of the NeonDojo experiment directory. Use a fresh output directory and the Python environment from the [training guide](../../docs/training-guide.md). The December 15 run used Python 3.14, NumPy 2.5.5 and PyTorch 2.15.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python tools/stage122_contact.py "$DATA/splits/development" runs/stage122
```

- Encode each legal afterstate from the next roller's perspective. The mover wants **lower** opponent equity. Reuse the differentiable nested probability constraints from [the ranking experiment](../../tools/grandmaster_ranking.py). Rust adjudicates terminal successors exactly. Exclude turns with such alternatives from fitting.
- For each decision, pair GNUbg's best play with the parent's selection. If the parent already chose it, use its strongest other play. Weight parent losses of at least 20 mEq threefold and losses from 5 to below 20 mEq by 1.5. Fit the mover's equity gap with a smooth L1 loss and limit the target to 80 mEq. Penalize drift in all five probabilities.
- Cache the first three hidden layers. Try updating the output layer for 12 epochs at 0.00015 and the last two hidden layers plus output for 8 epochs at 0.000012. Both start from the parent and use the same shuffle seed `1226709`, batches of 256 and AdamW without weight decay. The two fits run sequentially.
- Choose one epoch by the lowest validation PR over all alternatives, breaking ties by the smallest root mean squared change in probabilities. `fit.json` stores both curves, parity, revision, trainer digest and model hashes. `selected.pt` is the checkpoint and `selected.bin` its BGNV export. A selected checkpoint can still be weaker than the parent.

## Independent checks

Run the native `compare` and `--contact` review steps in NeonDojo using that one fixed export. The application experiment applies the candidate only to root slots 1, 8, 10, 13 and 14. It measures checker PR at raw 1-ply in NeonDojo, equivalent to PureTD 0-ply.

For a separate [Tier 1 screen](../../docs/evaluation-and-gates.md), run the network on **every** turn in 5,000 pairs of cubeless games against its parent. The independent 4L model estimates dice luck. Positive adjusted mEq per game favor the candidate. Keep this result separate from PR.

```sh
bash c_api/build.sh neon
.venv/bin/python experiments/head_to_head/variance.py --backend neon --game-mode cubeless-money \
    --side1 runs/stage122/selected.pt \
    --side2 best_models/experimental/cubeless_prob5_768_768_512_256_256.pt \
    --reference best_models/cubeless_prob5_512_512_256_256.pt \
    --single-pass --pairs 5000 --workers 9 --chunk-pairs 50 --seed 12287903 \
    --out runs/stage122/h2h.npz
```

Check the luck centering statistic and extreme payoffs in `h2h.json` before using the result. A fresh confirmation sample and the remaining evaluation gates are required before promotion.

## December 15, 2026 result

The trainer used 20,492 training decisions and 3,302 validation decisions. The best head-only checkpoint scored 0.661 validation PR. The best tail checkpoint was epoch 1 at 0.649. The native parent scored 0.627. The selected model reduced training PR from 0.786 to 0.767. Two parent choices differed between Torch and Rust on validation. The native evaluator reproduced the selected validation PR. A second fit reproduced the checkpoint, export and training report byte for byte.

| Artifact | SHA-256 |
| --- | --- |
| Parent export | `8acaf7315f8a4640fbae74cd24380a123e13ae7cfd271c2458c0bf785fd9b37f` |
| Selected checkpoint | `7a5a354605e0d309b9b24ec084b476ad3cf0d66434cc3024c74ae3d8978e86b7` |
| Selected export | `00b2600905706550b2df19d9aa2345fa11f5c4ff995786fb121849a55a72be3e` |

On 33,218 independent decisions the five-category candidate scored 0.657 PR against 0.661 for the parent. The paired change was −0.0047 (95% interval −0.0113 to +0.0017). Among the 11,784 targeted decisions the change was −0.0133 (−0.0316 to +0.0046). Both intervals include zero.

The separate all-turn PureTD screen gave **+0.859 mEq per game** adjusted for dice luck (95% interval +0.002 to +1.717), raw −5.600 (−16.897 to +5.697). The paired luck z-score was −1.124 and no absolute payoff exceeded 128. The adjusted mean falls short of the +1.5 mEq screening threshold for Prob5. **Keep the parent.**
