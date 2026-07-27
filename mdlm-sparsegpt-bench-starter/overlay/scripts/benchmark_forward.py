#!/usr/bin/env python
"""Measure one denoiser forward pass before or after loading pruned weights."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import time

import hydra
import torch

from _merged_common import load_calibration_dataloader, load_mdlm
from pruning.calibration import collect_calibration_batches, materialize_ema


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return ordered[index]


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(config) -> None:
    if "benchmark" not in config:
        raise RuntimeError("Add +benchmark=forward to the command.")

    model, tokenizer = load_mdlm(config)
    materialize_ema(model)
    device = next(model.backbone.parameters()).device

    pruned_path = config.benchmark.get("pruned_path", None)
    if pruned_path:
        artifact = torch.load(
            Path(str(pruned_path)).expanduser().resolve(),
            map_location="cpu",
            weights_only=False,
        )
        model.backbone.load_state_dict(artifact["backbone_state_dict"], strict=True)
    model.ema = None

    loader = load_calibration_dataloader(config, tokenizer)
    batch = collect_calibration_batches(
        model,
        loader,
        num_batches=1,
        device=device,
        sequence_length=int(config.benchmark.sequence_length),
        timestep_mode=str(config.benchmark.timestep_mode),
    )[0]

    warmup = int(config.benchmark.warmup)
    iterations = int(config.benchmark.iterations)
    for _ in range(warmup):
        with torch.no_grad():
            model.backbone(batch.xt, batch.conditioning)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    timings_ms: list[float] = []
    for _ in range(iterations):
        if device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            with torch.no_grad():
                model.backbone(batch.xt, batch.conditioning)
            end.record()
            torch.cuda.synchronize(device)
            timings_ms.append(float(start.elapsed_time(end)))
        else:
            started = time.perf_counter()
            with torch.no_grad():
                model.backbone(batch.xt, batch.conditioning)
            timings_ms.append((time.perf_counter() - started) * 1000.0)

    result = {
        "checkpoint": str(config.eval.checkpoint_path),
        "pruned_path": None if not pruned_path else str(pruned_path),
        "device": str(device),
        "batch_size": int(batch.xt.shape[0]),
        "sequence_length": int(batch.xt.shape[1]),
        "iterations": iterations,
        "mean_ms": statistics.fmean(timings_ms),
        "median_ms": statistics.median(timings_ms),
        "p95_ms": _percentile(timings_ms, 0.95),
        "min_ms": min(timings_ms),
        "max_ms": max(timings_ms),
        "peak_cuda_bytes": (
            int(torch.cuda.max_memory_allocated(device))
            if device.type == "cuda"
            else None
        ),
    }
    print(json.dumps(result, indent=2))

    output = Path(str(config.benchmark.output)).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
