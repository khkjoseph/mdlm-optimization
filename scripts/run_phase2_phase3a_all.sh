#!/bin/bash

set -u

ROOT="$(pwd)"

MASTER_LOG_DIR="$ROOT/experiments/master_logs"

mkdir -p "$MASTER_LOG_DIR"


echo "===================================================="
echo "1/5 PHASE 2 REPRESENTATION SWEEP"
echo "===================================================="

bash scripts/run_phase2_sweep.sh


echo
echo "===================================================="
echo "2/5 PHASE 2 VISUALIZATION"
echo "===================================================="

python scripts/plot_phase2_summary.py


echo
echo "===================================================="
echo "3/5 PHASE 3A — 100 STEPS, THREE SEEDS"
echo "===================================================="

python scripts/run_phase3a_reuse.py \
    --steps 100 \
    --seeds 1 2 3


echo
echo "===================================================="
echo "4/5 PHASE 3A — 200 STEPS, ONE SEED"
echo "===================================================="

python scripts/run_phase3a_reuse.py \
    --steps 200 \
    --seeds 1


echo
echo "===================================================="
echo "5/5 PHASE 3 VISUALIZATION"
echo "===================================================="

python scripts/plot_phase3a_reuse.py


echo
echo "===================================================="
echo "ALL EXPERIMENTS FINISHED"
echo "===================================================="

date

