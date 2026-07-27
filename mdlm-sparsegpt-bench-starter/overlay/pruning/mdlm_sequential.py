"""MDLM-specific SparseGPT orchestration.

The native path prunes ``models.dit.DIT.blocks`` sequentially, propagating the
output of each newly pruned block to the next block's calibration inputs. The
generic path uses full-model hooks and is intended for one-layer smoke tests or
architectures that do not expose the native DIT interface.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass
import gc
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from profiling.stage_timer import StageTimer
from .calibration import DiffusionCalibrationBatch
from .sparsegpt_core import SparseGPTPruner
from .targets import (
    NATIVE_DIT_TARGET_NAMES,
    select_linears_by_regex,
    select_native_dit_block_targets,
)


@dataclass(frozen=True)
class LayerPruningResult:
    block_index: int | None
    module_name: str
    rows: int
    columns: int
    target_sparsity: float
    actual_sparsity: float
    calibration_batches: int
    calibration_vectors: int
    predicted_error: float
    pruning_seconds: float
    damping: float
    pattern: str


def supports_native_dit(backbone: nn.Module) -> bool:
    required = ("vocab_embed", "sigma_map", "rotary_emb", "blocks", "output_layer")
    return all(hasattr(backbone, name) for name in required)


def _autocast_context(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def _hook_for(pruner: SparseGPTPruner):
    def hook(_module: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
        if not inputs or not torch.is_tensor(inputs[0]):
            raise RuntimeError("Expected tensor input in linear-layer hook.")
        tensor_output = output if torch.is_tensor(output) else None
        pruner.add_batch(inputs[0], tensor_output)

    return hook


@torch.no_grad()
def sequential_prune_native_dit(
    model: Any,
    calibration_batches: list[DiffusionCalibrationBatch],
    *,
    sparsity: float,
    prunen: int = 0,
    prunem: int = 0,
    blocksize: int = 128,
    percdamp: float = 0.01,
    target_names: Iterable[str] = NATIVE_DIT_TARGET_NAMES,
    max_blocks: int | None = None,
    timer: StageTimer | None = None,
) -> list[LayerPruningResult]:
    backbone = model.backbone
    if not supports_native_dit(backbone):
        raise TypeError(
            "Native sequential pruning requires a DIT backbone exposing "
            "vocab_embed, sigma_map, rotary_emb, blocks, and output_layer."
        )

    device = next(backbone.parameters()).device
    backbone.eval()

    states: list[tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]] = []
    context = timer.measure("prepare_native_block_inputs") if timer else nullcontext()
    with context:
        for batch in calibration_batches:
            hidden = backbone.vocab_embed(batch.xt)
            conditioning = F.silu(backbone.sigma_map(batch.conditioning))
            rotary = backbone.rotary_emb(hidden)
            states.append((hidden.detach(), rotary, conditioning.detach()))

    results: list[LayerPruningResult] = []
    number_of_blocks = len(backbone.blocks)
    if max_blocks is not None:
        number_of_blocks = min(number_of_blocks, max_blocks)

    for block_index in range(number_of_blocks):
        block = backbone.blocks[block_index]
        targets = select_native_dit_block_targets(block, target_names)
        pruners = {name: SparseGPTPruner(layer) for name, layer in targets.items()}
        handles = [
            targets[name].register_forward_hook(_hook_for(pruners[name]))
            for name in targets
        ]

        context = (
            timer.measure(f"block_{block_index:02d}_hessian_collection")
            if timer
            else nullcontext()
        )
        with context:
            with _autocast_context(device):
                for hidden, rotary, conditioning in states:
                    block(hidden, rotary, conditioning, seqlens=None)

        for handle in handles:
            handle.remove()

        for name, pruner in pruners.items():
            context = (
                timer.measure(f"block_{block_index:02d}_{name}_prune")
                if timer
                else nullcontext()
            )
            with context:
                stats = pruner.prune(
                    sparsity,
                    prunen=prunen,
                    prunem=prunem,
                    blocksize=blocksize,
                    percdamp=percdamp,
                )
            results.append(
                LayerPruningResult(
                    block_index=block_index,
                    module_name=name,
                    rows=stats.rows,
                    columns=stats.columns,
                    target_sparsity=stats.target_sparsity,
                    actual_sparsity=stats.actual_sparsity,
                    calibration_batches=stats.calibration_batches,
                    calibration_vectors=stats.calibration_vectors,
                    predicted_error=stats.predicted_error,
                    pruning_seconds=stats.elapsed_seconds,
                    damping=stats.damping,
                    pattern=stats.pattern,
                )
            )
            pruner.free()

        next_states: list[
            tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]
        ] = []
        context = (
            timer.measure(f"block_{block_index:02d}_propagate_pruned_outputs")
            if timer
            else nullcontext()
        )
        with context:
            with _autocast_context(device):
                for hidden, rotary, conditioning in states:
                    output = block(hidden, rotary, conditioning, seqlens=None)
                    next_states.append((output.detach(), rotary, conditioning))
        states = next_states
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return results


@torch.no_grad()
def generic_prune_with_full_model_hooks(
    model: Any,
    calibration_batches: list[DiffusionCalibrationBatch],
    *,
    include_regex: str,
    exclude_regex: str | None,
    max_layers: int | None,
    sparsity: float,
    prunen: int = 0,
    prunem: int = 0,
    blocksize: int = 128,
    percdamp: float = 0.01,
    timer: StageTimer | None = None,
) -> list[LayerPruningResult]:
    """Generic fallback; keep ``max_layers`` small to avoid Hessian OOM."""

    targets = select_linears_by_regex(
        model.backbone,
        include=include_regex,
        exclude=exclude_regex,
        max_layers=max_layers,
    )
    pruners = {name: SparseGPTPruner(layer) for name, layer in targets.items()}
    handles = [
        targets[name].register_forward_hook(_hook_for(pruners[name]))
        for name in targets
    ]

    device = next(model.backbone.parameters()).device
    model.eval()
    context = timer.measure("generic_full_forward_hessian_collection") if timer else nullcontext()
    with context:
        with _autocast_context(device):
            for batch in calibration_batches:
                model.forward(batch.xt, batch.conditioning)

    for handle in handles:
        handle.remove()

    results: list[LayerPruningResult] = []
    for name, pruner in pruners.items():
        context = timer.measure(f"generic_{name}_prune") if timer else nullcontext()
        with context:
            stats = pruner.prune(
                sparsity,
                prunen=prunen,
                prunem=prunem,
                blocksize=blocksize,
                percdamp=percdamp,
            )
        results.append(
            LayerPruningResult(
                block_index=None,
                module_name=name,
                rows=stats.rows,
                columns=stats.columns,
                target_sparsity=stats.target_sparsity,
                actual_sparsity=stats.actual_sparsity,
                calibration_batches=stats.calibration_batches,
                calibration_vectors=stats.calibration_vectors,
                predicted_error=stats.predicted_error,
                pruning_seconds=stats.elapsed_seconds,
                damping=stats.damping,
                pattern=stats.pattern,
            )
        )
        pruner.free()
    return results


def results_to_dicts(results: Iterable[LayerPruningResult]) -> list[dict[str, Any]]:
    return [asdict(result) for result in results]
