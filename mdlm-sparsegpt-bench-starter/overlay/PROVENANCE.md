# File provenance

This repository is assembled by `bootstrap_from_existing.sh`. The script records
exact local commit hashes in `SOURCE_REVISIONS.txt` whenever the source folders
are Git checkouts.

## Inherited unchanged from MDLM

The destination repository starts as a copy of the complete local MDLM checkout,
excluding `.git`, `outputs`, `wandb`, `watch_folder`, and Python caches. Important
files include:

| Destination | Source |
|---|---|
| `main.py` | `kuleshov-group/mdlm/main.py` |
| `diffusion.py` | `kuleshov-group/mdlm/diffusion.py` |
| `dataloader.py` | `kuleshov-group/mdlm/dataloader.py` |
| `noise_schedule.py` | `kuleshov-group/mdlm/noise_schedule.py` |
| `utils.py` | `kuleshov-group/mdlm/utils.py` |
| `models/dit.py` | `kuleshov-group/mdlm/models/dit.py` |
| `models/ema.py` | `kuleshov-group/mdlm/models/ema.py` |
| other `models/*` | same path in `kuleshov-group/mdlm` |
| `configs/*` | same path in `kuleshov-group/mdlm` |
| original `scripts/*` | same path in `kuleshov-group/mdlm` |
| `requirements.yaml` | `kuleshov-group/mdlm/requirements.yaml` |
| `LICENSE` | `kuleshov-group/mdlm/LICENSE` |
| `README_MDLM_UPSTREAM.md` | original MDLM `README.md` |

MDLM is the base because checkpoint loading, tokenization, noise scheduling,
forward corruption, diffusion loss, sampling, and validation already work there.

## Copied exactly from SparseGPT, reference-only

These files are kept under `third_party/sparsegpt_reference/` for auditing and
license compliance. Runtime scripts do not import them.

| Destination | Source |
|---|---|
| `original_sparsegpt.py` | `IST-DASLab/sparsegpt/sparsegpt.py` |
| `original_modelutils.py` | `IST-DASLab/sparsegpt/modelutils.py` |
| `README_UPSTREAM.md` | `IST-DASLab/sparsegpt/README.md` |
| `LICENSE` | `IST-DASLab/sparsegpt/LICENSE` |

The OPT/BLOOM/LLaMA orchestration and old dependency assumptions are deliberately
not copied into the runtime path.

## Newly implemented for this merged repository

| File | Role and upstream concepts used |
|---|---|
| `pruning/sparsegpt_core.py` | New minimal `nn.Linear` adaptation of the algorithm in SparseGPT `sparsegpt.py`; no quantization or model-specific imports. |
| `pruning/calibration.py` | New adapter that mirrors MDLM `_sample_t`, `_forward_pass_diffusion`, and `q_xt` to create `(x_t, conditioning, t)` calibration data. |
| `pruning/targets.py` | New target discovery. Native names follow `DDiTBlock` in MDLM `models/dit.py`. |
| `pruning/mdlm_sequential.py` | New native DIT block-by-block pruning orchestration; the sequential propagation idea is based on SparseGPT `opt.py`, adapted to MDLM's block signature. |
| `pruning/sparsity.py` | New validation and CSV/JSON reporting. |
| `profiling/stage_timer.py` | New CPU/CUDA stage timer and memory recorder. |
| `scripts/_merged_common.py` | New shared wrapper around MDLM's tokenizer and checkpoint loader. |
| `scripts/inspect_backbone.py` | New architecture inspection entry point. |
| `scripts/prune_mdlm.py` | New pruning entry point. |
| `scripts/evaluate_pruned.py` | New evaluation wrapper that loads a pruned backbone and disables dense EMA replacement. |
| `scripts/benchmark_forward.py` | New denoiser-forward latency benchmark. |
| `configs/pruning/*.yaml` | New pruning experiment presets. |
| `configs/benchmark/*.yaml` | New benchmark presets. |
| `tests/test_sparsegpt_core.py` | New CPU unit tests for identity, unstructured sparsity, and 2:4 masks. |

## Files intentionally not used

`SparseGPT/opt.py`, `bloom.py`, `llama.py`, `datautils.py`, and `quant.py` are not
runtime dependencies. They assume causal Hugging Face models, old Transformers
interfaces, or quantization code that is not needed for the first MDLM pruning
baseline.
