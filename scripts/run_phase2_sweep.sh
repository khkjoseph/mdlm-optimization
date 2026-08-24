#!/bin/bash

set -u

ROOT="$(pwd)"

METRICS="$ROOT/experiments/phase2_drift/metrics"
RAW="$ROOT/experiments/phase2_drift/raw"

mkdir -p "$METRICS" "$RAW"

run_one () {

    STEPS=$1
    SEED=$2

    CSV="$METRICS/ddpm_s${STEPS}_seed${SEED}_rep.csv"
    LOG="$RAW/ddpm_s${STEPS}_seed${SEED}_rep.log"

    echo
    echo "===================================================="
    echo "Phase 2: steps=$STEPS seed=$SEED"
    echo "===================================================="

    if [ -s "$CSV" ]; then
        echo "Already exists -> skipping:"
        echo "$CSV"
        return
    fi

    timeout 30m env \
        MDLM_REP_DRIFT=1 \
        MDLM_REP_DRIFT_CSV="$CSV" \
        python main.py \
          mode=sample_eval \
          data=openwebtext-split \
          data.cache_dir="$HOME/.cache/mdlm/data" \
          model=small \
          parameterization=subs \
          backbone=hf_dit \
          model.length=1024 \
          eval.checkpoint_path="$ROOT/checkpoints/mdlm-owt" \
          sampling.predictor=ddpm \
          sampling.steps="$STEPS" \
          sampling.num_sample_batches=1 \
          loader.global_batch_size=1 \
          loader.eval_global_batch_size=1 \
          loader.eval_batch_size=1 \
          seed="$SEED" \
          +wandb.offline=true \
          > "$LOG" 2>&1

    CODE=$?

    if [ $CODE -eq 0 ]; then
        echo "SUCCESS"
        echo "$CSV"
    else
        echo "FAILED: exit code $CODE"
        echo "$LOG"
    fi
}


# Main Phase-2 measurements
for SEED in 1 2 3
do
    run_one 100 "$SEED"
    run_one 200 "$SEED"
done


# Fine-step diagnostics
run_one 500 1
run_one 1000 1


echo
echo "===================================================="
echo "Phase 2 sweep finished"
echo "===================================================="
