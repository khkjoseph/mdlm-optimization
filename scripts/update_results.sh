#!/bin/bash

set -e

echo "======================================"
echo "Updating inference summary"
echo "======================================"

python scripts/summarize_inference.py


echo
echo "======================================"
echo "Generating plots"
echo "======================================"

python scripts/plot_inference.py


echo
echo "======================================"
echo "Finished"
echo "======================================"

echo
echo "Results:"
echo "experiments/phase1_baseline/metrics/results.csv"

echo
echo "Plots:"
echo "experiments/phase1_baseline/plots/"

