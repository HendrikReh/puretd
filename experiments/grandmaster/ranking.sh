#!/bin/bash
# Run from a prepared PureTD checkout with the completed pre-bearoff study.
set -euo pipefail
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
prior=${1:?usage: ranking.sh PRE_BEAROFF_RUN NEW_RUN}
out=${2:?use a fresh directory}
ex=rust/target/release/examples
wide=local-exports/experimental/cubeless_prob5_768_768_512_256_256.bin
parent=best_models/experimental/cubeless_prob5_768_768_512_256_256.pt
ref=best_models/cubeless_prob5_512_512_256_256.pt
py=.venv/bin/python

mkdir "$out"
mkdir "$out"/{validation,log}
"$py" tools/grandmaster_ranking.py fit "$prior" "$out" >"$out/log/train-all"
"$ex/label_bank" --mode prob5 --model "$wide" --bearoff local-exports/bg_bearoff_c.bin \
    --out "$out/validation/new.npz" --broad-positions 0 --hard-positions 80 \
    --pre-bearoff --hard-weight 1 --rollout-trials 324 --rollout-truncate 32 \
    --rollout-vr-plies 8 --threads 10 --seed 840200 --checkpoint-every 12 \
    --metrics-log "$out/validation/metrics.jsonl" >"$out/log/bank" 2>&1
"$py" tools/grandmaster_ranking.py evaluate "$prior" "$out" >"$out/validation/report.json"

duel() {
    local group=$1 name=$2 dice=$3 first=$4 second=$5
    "$py" experiments/head_to_head/variance.py --backend neon --single-pass \
        --game-mode cubeless-money --workers 10 --chunk-pairs 50 --pairs 5000 \
        --seed "$dice" --side1 "$first" --side2 "$second" --reference "$ref" \
        --out "$out/$group/$name.npz" --metrics-log "$out/$group/$name.metrics.jsonl" \
        >"$out/log/$name" 2>&1 || { tail -15 "$out/log/$name"; exit 1; }
    tail -4 "$out/log/$name"
}

mkdir "$out"/{games,controls,search}
for seed in 840201 840202; do
    dice=$seed
    for arm in bce rank balanced; do
        dice=$((dice + 100))
        duel games "$seed-$arm" "$dice" "$out/fit/$seed/$arm.pt" "$parent"
    done
    for arm in rank balanced; do
        dice=$((dice + 100))
        duel controls "$seed-$arm-vs-bce" "$dice" "$out/fit/$seed/$arm.pt" "$out/fit/$seed/bce.pt"
    done
done

"$py" tools/grandmaster_ranking.py select "$prior" "$out"
grade() {
    "$ex/bench_phase6_3ply" --reference-dir "$out/search/refs" --model "$2" \
        --mode prob5jan --n-checker 960 --n-cube 0 --stride 1 --threads 10 --skip-3ply \
        --decisions "$out/search/$1.jsonl" >"$out/log/search-$1" 2>&1 \
        || { tail -15 "$out/log/search-$1"; exit 1; }
}
grade wide "$wide"
for seed in 840201 840202; do
    for arm in bce rank balanced; do
        grade "$seed-$arm" "$out/fit/$seed/$arm.bin"
    done
done
"$py" tools/grandmaster_contact.py score "$out/search/wide.jsonl" \
    "$out/search/"84020{1,2}-{bce,rank,balanced}.jsonl --pre-bearoff >"$out/search/score.json"
