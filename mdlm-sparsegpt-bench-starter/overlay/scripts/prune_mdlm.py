#!/usr/bin/env python
"""Prune MDLM with diffusion-corrupted SparseGPT calibration data."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time

import hydra
import torch

from _merged_common import load_calibration_dataloader, load_mdlm
from profiling.stage_timer import StageTimer
from pruning.calibration import collect_calibration_batches, materialize_ema
from pruning.mdlm_sequential import (
    generic_prune_with_full_model_hooks,
    results_to_dicts,
    sequential_prune_native_dit,
    supports_native_dit,
)
from pruning.sparsity import (
    linear_sparsity_report,
    weighted_linear_sparsity,
    write_csv,
    write_json,
)


def _require_pruning_config(config):
    if "pruning" not in config:
        raise RuntimeError(
            "No pruning config is active. Add +pruning=sparsegpt_smoke or "
            "+pruning=sparsegpt_full_30 to the command."
        )
    return config.pruning


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(config) -> None:
    pruning = _require_pruning_config(config)
    torch.manual_seed(int(config.seed))

    model, tokenizer = load_mdlm(config)
    device = next(model.backbone.parameters()).device
    timer = StageTimer(device)

    with timer.measure("materialize_ema"):
        ema_materialized = materialize_ema(model)

    with timer.measure("load_calibration_data"):
        calibration_loader = load_calibration_dataloader(config, tokenizer)
        calibration_batches = collect_calibration_batches(
            model,
            calibration_loader,
            num_batches=int(pruning.calibration_batches),
            device=device,
            sequence_length=int(pruning.sequence_length),
            timestep_mode=str(pruning.timestep_mode),
            fixed_t=(
                None
                if pruning.get("fixed_t", None) is None
                else float(pruning.fixed_t)
            ),
        )

    engine = str(pruning.engine)
    if engine == "auto":
        engine = "native_sequential" if supports_native_dit(model.backbone) else "generic"

    if engine == "native_sequential":
        results = sequential_prune_native_dit(
            model,
            calibration_batches,
            sparsity=float(pruning.sparsity),
            prunen=int(pruning.prunen),
            prunem=int(pruning.prunem),
            blocksize=int(pruning.blocksize),
            percdamp=float(pruning.percdamp),
            target_names=tuple(pruning.target_names),
            max_blocks=(
                None
                if pruning.get("max_blocks", None) is None
                else int(pruning.max_blocks)
            ),
            timer=timer,
        )
    elif engine == "generic":
        results = generic_prune_with_full_model_hooks(
            model,
            calibration_batches,
            include_regex=str(pruning.generic_include_regex),
            exclude_regex=(
                None
                if pruning.get("generic_exclude_regex", None) is None
                else str(pruning.generic_exclude_regex)
            ),
            max_layers=(
                None
                if pruning.get("generic_max_layers", None) is None
                else int(pruning.generic_max_layers)
            ),
            sparsity=float(pruning.sparsity),
            prunen=int(pruning.prunen),
            prunem=int(pruning.prunem),
            blocksize=int(pruning.blocksize),
            percdamp=float(pruning.percdamp),
            timer=timer,
        )
    else:
        raise ValueError(f"Unknown pruning engine: {engine}")

    output_dir = Path(str(pruning.output_dir)).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_name = str(pruning.run_name)

    layer_results = results_to_dicts(results)
    sparsity_report = linear_sparsity_report(model.backbone)
    metadata = {
        "created_unix": time.time(),
        "source_checkpoint": str(config.eval.checkpoint_path),
        "backbone_config": str(config.backbone),
        "backbone_type": f"{type(model.backbone).__module__}.{type(model.backbone).__name__}",
        "engine": engine,
        "ema_materialized": ema_materialized,
        "seed": int(config.seed),
        "pruning": {
            "sparsity": float(pruning.sparsity),
            "prunen": int(pruning.prunen),
            "prunem": int(pruning.prunem),
            "blocksize": int(pruning.blocksize),
            "percdamp": float(pruning.percdamp),
            "calibration_batches": int(pruning.calibration_batches),
            "sequence_length": int(pruning.sequence_length),
            "timestep_mode": str(pruning.timestep_mode),
            "target_names": list(pruning.target_names),
        },
        "weighted_linear_sparsity": weighted_linear_sparsity(sparsity_report),
        "layer_results": layer_results,
    }

    checkpoint_path = output_dir / f"{run_name}.pt"
    with timer.measure("save_pruned_backbone"):
        torch.save(
            {
                "backbone_state_dict": {
                    key: value.detach().cpu()
                    for key, value in model.backbone.state_dict().items()
                },
                "noise_state_dict": {
                    key: value.detach().cpu()
                    for key, value in model.noise.state_dict().items()
                },
                "metadata": metadata,
            },
            checkpoint_path,
        )

    write_csv(output_dir / f"{run_name}_layers.csv", layer_results)
    write_csv(output_dir / f"{run_name}_sparsity.csv", sparsity_report)
    write_json(output_dir / f"{run_name}_metadata.json", metadata)
    timer.write_json(output_dir / f"{run_name}_profile.json")

    print(json.dumps(metadata, indent=2))
    print(f"\nSaved pruned backbone: {checkpoint_path}")


if __name__ == "__main__":
    main()
