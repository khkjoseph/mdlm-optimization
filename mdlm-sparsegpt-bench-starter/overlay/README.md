# MDLM–SparseGPT Benchmark Repository

A minimal research testbed that keeps MDLM as the executable base and adds a
small diffusion-aware SparseGPT adapter, profiling, sparsity verification, and
pruned-backbone evaluation.

Read `PROVENANCE.md` before modifying the code.

## 1. Build from your existing local repositories

From the downloaded starter directory:

```bash
bash bootstrap_from_existing.sh \
  /home/khkjoseph/mdlm \
  /home/khkjoseph/sparsegpt \
  /home/khkjoseph/mdlm-sparsegpt-bench
cd /home/khkjoseph/mdlm-sparsegpt-bench
```

The destination is a fresh MDLM copy. Exact SparseGPT source is stored only in
`third_party/sparsegpt_reference/`; runtime code uses the adapted solver in
`pruning/sparsegpt_core.py`.

## 2. Use the working MDLM environment

```bash
conda activate mdlm
python -m pytest -q tests/test_sparsegpt_core.py
```

Do not merge SparseGPT's old environment into MDLM's environment.

## 3. Inspect the checkpoint before pruning

Use the same Hydra overrides that made dense MDLM run successfully. For a local
Lightning checkpoint with native DIT:

```bash
python scripts/inspect_backbone.py \
  mode=ppl_eval \
  eval.checkpoint_path=/path/to/mdlm.ckpt \
  data=openwebtext-split \
  model=small \
  backbone=dit \
  parameterization=subs \
  model.length=128 \
  +wandb.offline=true
```

For the Hugging Face checkpoint, use `backbone=hf_dit`. Inspect the printed names
and change `generic_include_regex` in the smoke config when necessary.

## 4. Run the first smoke prune

Native DIT uses sequential block pruning. `hf_dit` falls back to one matched
linear layer to avoid holding every Hessian at once.

```bash
python scripts/prune_mdlm.py \
  mode=ppl_eval \
  eval.checkpoint_path=/path/to/mdlm.ckpt \
  data=openwebtext-split \
  model=small \
  backbone=dit \
  parameterization=subs \
  model.length=128 \
  loader.batch_size=2 \
  loader.eval_batch_size=2 \
  +pruning=sparsegpt_smoke \
  +wandb.offline=true \
  hydra.job.chdir=False
```

The output contains:

- `*.pt`: pruned backbone and noise schedule state;
- `*_layers.csv`: layer-level pruning time, Hessian size, and error estimate;
- `*_sparsity.csv`: exact zeros by linear layer;
- `*_profile.json`: stage time and peak CUDA allocation;
- `*_metadata.json`: checkpoint and calibration provenance.

## 5. Evaluate the pruned artifact

```bash
python scripts/evaluate_pruned.py \
  mode=ppl_eval \
  eval.checkpoint_path=/path/to/original/mdlm.ckpt \
  data=openwebtext-split \
  model=small \
  backbone=dit \
  parameterization=subs \
  model.length=128 \
  loader.batch_size=2 \
  loader.eval_batch_size=2 \
  +benchmark=pruned_eval \
  benchmark.pruned_path=/absolute/path/results/checkpoints/sparsegpt_smoke.pt \
  +wandb.offline=true \
  hydra.job.chdir=False
```

The original checkpoint is loaded first, its EMA weights are materialized, then
the pruned backbone replaces them and EMA swapping is disabled.

## 6. Compare dense and pruned forward latency

Dense:

```bash
python scripts/benchmark_forward.py \
  mode=ppl_eval \
  eval.checkpoint_path=/path/to/original/mdlm.ckpt \
  data=openwebtext-split model=small backbone=dit parameterization=subs \
  model.length=128 loader.batch_size=1 loader.eval_batch_size=1 \
  +benchmark=forward \
  benchmark.output=results/metrics/dense_forward.json \
  +wandb.offline=true hydra.job.chdir=False
```

Pruned:

```bash
python scripts/benchmark_forward.py \
  mode=ppl_eval \
  eval.checkpoint_path=/path/to/original/mdlm.ckpt \
  data=openwebtext-split model=small backbone=dit parameterization=subs \
  model.length=128 loader.batch_size=1 loader.eval_batch_size=1 \
  +benchmark=forward \
  benchmark.pruned_path=/absolute/path/results/checkpoints/sparsegpt_smoke.pt \
  benchmark.output=results/metrics/pruned_forward.json \
  +wandb.offline=true hydra.job.chdir=False
```

Unstructured zero weights still use dense matrix-multiplication kernels, so a
latency improvement is not expected yet. This benchmark verifies that claim on
your hardware.

## 7. Full 30% native-DIT baseline

Only after the smoke prune, reload, finite-loss, and EMA tests pass:

```bash
# Replace the same model/data/checkpoint overrides used above.
python scripts/prune_mdlm.py ... \
  +pruning=sparsegpt_full_30 \
  hydra.job.chdir=False
```

## Current scope

Implemented:

- native `models.dit.DIT` sequential pruning;
- generic limited-layer hook mode for architecture discovery;
- uniform/low/middle/high timestep calibration;
- unstructured and N:M masks;
- EMA materialization;
- layer sparsity, pruning cost, CUDA memory, and forward latency reports.

Not yet implemented:

- HF `hf_dit` block-sequential adapter;
- actual sparse CUDA kernel conversion;
- timestep-binned NELBO benchmark;
- sampling-call instrumentation;
- ELSA or soft-mask recovery.
