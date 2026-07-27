#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage:
  bash bootstrap_from_existing.sh <MDLM_DIR> <SPARSEGPT_DIR> <DEST_DIR>

Example:
  bash bootstrap_from_existing.sh \
    /home/khkjoseph/mdlm \
    /home/khkjoseph/sparsegpt \
    /home/khkjoseph/mdlm-sparsegpt-bench
USAGE
}

if [[ $# -ne 3 ]]; then
  usage
  exit 2
fi

MDLM_DIR=$(realpath "$1")
SPARSEGPT_DIR=$(realpath "$2")
DEST_DIR=$(realpath -m "$3")
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

for required in \
  "$MDLM_DIR/main.py" \
  "$MDLM_DIR/diffusion.py" \
  "$MDLM_DIR/models/dit.py" \
  "$SPARSEGPT_DIR/sparsegpt.py" \
  "$SPARSEGPT_DIR/modelutils.py"; do
  if [[ ! -f "$required" ]]; then
    echo "Missing required source file: $required" >&2
    exit 1
  fi
done

if [[ -e "$DEST_DIR" ]] && [[ -n "$(find "$DEST_DIR" -mindepth 1 -maxdepth 1 2>/dev/null || true)" ]]; then
  echo "Destination must be empty or absent: $DEST_DIR" >&2
  exit 1
fi

mkdir -p "$DEST_DIR"

# MDLM is the executable base. Exclude generated artifacts and its Git history.
rsync -a \
  --exclude='.git/' \
  --exclude='outputs/' \
  --exclude='wandb/' \
  --exclude='watch_folder/' \
  --exclude='__pycache__/' \
  "$MDLM_DIR/" "$DEST_DIR/"

# Preserve the upstream MDLM README before installing the merged-project README.
if [[ -f "$DEST_DIR/README.md" ]]; then
  mv "$DEST_DIR/README.md" "$DEST_DIR/README_MDLM_UPSTREAM.md"
fi

# Keep exact SparseGPT source files only as audited references. Runtime imports use
# pruning/sparsegpt_core.py, which removes OPT/BLOOM assumptions and quantization.
mkdir -p "$DEST_DIR/third_party/sparsegpt_reference"
cp "$SPARSEGPT_DIR/sparsegpt.py" \
  "$DEST_DIR/third_party/sparsegpt_reference/original_sparsegpt.py"
cp "$SPARSEGPT_DIR/modelutils.py" \
  "$DEST_DIR/third_party/sparsegpt_reference/original_modelutils.py"
cp "$SPARSEGPT_DIR/README.md" \
  "$DEST_DIR/third_party/sparsegpt_reference/README_UPSTREAM.md"
cp "$SPARSEGPT_DIR/LICENSE" \
  "$DEST_DIR/third_party/sparsegpt_reference/LICENSE"

# Add all newly implemented adapter, pruning, benchmark, and test files.
rsync -a "$SCRIPT_DIR/overlay/" "$DEST_DIR/"

{
  echo "Created: $(date -Iseconds)"
  echo "MDLM source: $MDLM_DIR"
  echo "SparseGPT source: $SPARSEGPT_DIR"
  if git -C "$MDLM_DIR" rev-parse HEAD >/dev/null 2>&1; then
    echo "MDLM commit: $(git -C "$MDLM_DIR" rev-parse HEAD)"
  else
    echo "MDLM commit: unavailable (not a Git checkout)"
  fi
  if git -C "$SPARSEGPT_DIR" rev-parse HEAD >/dev/null 2>&1; then
    echo "SparseGPT commit: $(git -C "$SPARSEGPT_DIR" rev-parse HEAD)"
  else
    echo "SparseGPT commit: unavailable (not a Git checkout)"
  fi
} > "$DEST_DIR/SOURCE_REVISIONS.txt"

cat > "$DEST_DIR/.gitignore" <<'GITIGNORE'
__pycache__/
*.py[cod]
.pytest_cache/
.mypy_cache/
wandb/
outputs/
watch_folder/
results/checkpoints/*.pt
results/checkpoints/*.ckpt
results/profiles/*.json
results/profiles/*.jsonl
results/metrics/*.csv
results/metrics/*.json
config_tree.txt
GITIGNORE

if command -v git >/dev/null 2>&1; then
  git -C "$DEST_DIR" init >/dev/null
fi

printf '\nRepository created at:\n  %s\n\n' "$DEST_DIR"
printf 'Next:\n  cd %q\n  conda env create -f requirements.yaml   # only if the mdlm env does not already exist\n  conda activate mdlm\n  python scripts/inspect_backbone.py <your normal MDLM Hydra overrides>\n' "$DEST_DIR"
