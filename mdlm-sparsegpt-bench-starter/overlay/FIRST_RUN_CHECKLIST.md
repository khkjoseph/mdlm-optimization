# First-run checklist

1. Run `python -m pytest -q tests/test_sparsegpt_core.py`.
2. Run `scripts/inspect_backbone.py` with the exact dense MDLM overrides.
3. Confirm whether `Has native blocks` is `True`.
4. Run `+pruning=sparsegpt_smoke` only.
5. Confirm the output layer CSV contains the intended layer(s).
6. Confirm all saved weights and evaluation losses are finite.
7. Evaluate the saved `*.pt` using `scripts/evaluate_pruned.py`.
8. Compare dense and pruned forward benchmarks.
9. Commit this working smoke baseline before expanding to 30% full-model pruning.
