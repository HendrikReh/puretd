#!/bin/bash
# Run from a prepared PureTD checkout. See CONTACT.md for inputs and analysis.
set -euo pipefail
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mode=()
if [[ ${1:-} == --extreme || ${1:-} == --pre-bearoff ]]; then
    mode=("$1")
    shift
fi
out=${2:?use contact.sh [--extreme|--pre-bearoff] PHASE RUN_DIRECTORY [REFERENCE_DIRECTORY] [PRIOR_RUN]}
ex=rust/target/release/examples
wide=local-exports/experimental/cubeless_prob5_768_768_512_256_256.bin
base=local-exports/cubeless_prob5_512_512_256_256.bin
parent=best_models/experimental/cubeless_prob5_768_768_512_256_256.pt
ref=best_models/cubeless_prob5_512_512_256_256.pt
seeds=(20261217 20261218)
selection=--trapped-contact
mining_seed=20261216
roots=1088
truncate=16
interval=36
if [[ ${mode[0]:-} == --pre-bearoff ]]; then
    seeds=(840101 840102)
    selection=--pre-bearoff
    mining_seed=840100
    roots=160
    truncate=32
    interval=12
elif [[ ${mode[0]:-} == --extreme ]]; then
    seeds=(731021 731022)
    selection=--extreme-contact
    mining_seed=731020
fi
mkdir -p "$out"/{a,b,c,d,log}

contact() {
    .venv/bin/python tools/grandmaster_contact.py "$@"
}

grade() {
    local phase=$1 name=$2 weights=$3 suite=$4 n=$5 cubes=$6 stride=$7
    shift 7
    local log="$out/log/$phase-$name"
    "$ex/bench_phase6_3ply" --reference-dir "$suite" --model "$weights" \
        --mode prob5jan --n-checker "$n" --n-cube "$cubes" --stride "$stride" \
        --threads 10 --skip-3ply --decisions "$out/$phase/$name.jsonl" "$@" \
        >"$log" 2>&1 || { tail -15 "$log"; return 1; }
    grep -E "Loaded|Reference input" "$log"
}

duel() {
    local name=$1 first=$2 second=$3 seed=$4
    .venv/bin/python experiments/head_to_head/variance.py --backend neon \
        --single-pass --game-mode cubeless-money --workers 10 --chunk-pairs 50 \
        --pairs 5000 --seed "$seed" --side1 "$first" --side2 "$second" \
        --reference "$ref" --out "$out/d/$name.npz" \
        --metrics-log "$out/d/$name.metrics.jsonl" >"$out/log/$name" 2>&1 \
        || { tail -15 "$out/log/$name"; return 1; }
    tail -4 "$out/log/$name"
}

case "$1" in
a)
    if [[ $selection == --pre-bearoff ]]; then
        prior=${3:?provide the pip-gap run directory}
        .venv/bin/python tools/grandmaster_pre_bearoff.py prepare "$prior" "$out"
        grade a wide "$wide" "$out/a/refs" 120 0 1 --checker-trace "$out/a/trace.jsonl"
        .venv/bin/python tools/grandmaster_pre_bearoff.py diagnose "$prior" "$out" >"$out/a/score.json"
        exit 0
    fi
    suite=${3:?provide reference directory}
    if [[ ${#mode[@]} -gt 0 ]]; then
        prior=${4:?provide the previous contact run directory}
        contact split "$suite" "$out" "$prior/a/pilot.jsonl" "$prior/a/cubes.jsonl" \
            "$prior"/{a,d}/refs/*.jsonl
        grade d wide "$wide" "$out/d/refs" 960 400 1
        exit 0
    fi
    grade a pilot "$wide" "$suite" 240 94 7
    grade a cubes "$wide" "$suite" 0 450 1
    contact split "$suite" "$out" "$out/a/pilot.jsonl" "$out/a/cubes.jsonl"
    grade a 4l "$base" "$out/a/refs" 960 400 1
    grade a wide "$wide" "$out/a/refs" 960 400 1
    contact score "$out/a/4l.jsonl" "$out/a/wide.jsonl" >"$out/a/score.json"
    ;;
b)
    if [[ $selection == --extreme-contact ]]; then
        test -s "$out/d/wide.jsonl"
    else
        test -s "$out/a/score.json"
    fi
    if [[ ! -e "$out/b/hard.npz" ]]; then
        flags=()
        if [[ -e "$out/b/hard.npz.partial.npz" || -e "$out/b/hard.npz.partial.shards" ]]; then
            flags+=(--resume)
        fi
        "$ex/label_bank" --mode prob5 --model "$wide" --bearoff local-exports/bg_bearoff_c.bin \
            --out "$out/b/hard.npz" --broad-positions 0 --hard-positions "$roots" \
            "$selection" --hard-weight 1 --rollout-trials 324 --rollout-truncate "$truncate" \
            --rollout-vr-plies 8 --threads 10 --seed "$mining_seed" --checkpoint-every "$interval" \
            --metrics-log "$out/b/mining.jsonl" ${flags[@]+"${flags[@]}"} \
            >"$out/log/bank" 2>&1 || { tail -15 "$out/log/bank"; exit 1; }
    fi
    contact audit "$out" ${mode[@]+"${mode[@]}"}
    ;;
c)
    for seed in "${seeds[@]}"; do
        contact train "$out" "$seed" ${mode[@]+"${mode[@]}"}
    done
    ;;
d)
    for seed in "${seeds[@]}"; do
        dir="$out/c/$seed"
        duel "$seed-expert-parent" "$dir/expert.pt" "$parent" "$((seed + 100))"
        duel "$seed-control-parent" "$dir/control.pt" "$parent" "$((seed + 200))"
        duel "$seed-expert-control" "$dir/expert.pt" "$dir/control.pt" "$((seed + 300))"
    done
    if [[ $selection != --extreme-contact ]]; then
        grade d wide "$wide" "$out/d/refs" 960 400 1
    fi
    files=("$out/d/wide.jsonl")
    for seed in "${seeds[@]}"; do
        for arm in control expert; do
            grade d "$seed-$arm" "$out/c/$seed/$arm.bin" "$out/d/refs" 960 400 1
            files+=("$out/d/$seed-$arm.jsonl")
        done
    done
    contact score "${files[@]}" ${mode[@]+"${mode[@]}"} >"$out/d/score.json"
    ;;
*) echo "Select a, b, c or d" >&2; exit 2 ;;
esac
