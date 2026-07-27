#!/usr/bin/env python
"""Evaluate a pruned-backbone artifact with MDLM's original validation path."""

from __future__ import annotations

from pathlib import Path

import hydra
import lightning as L
import torch

from _merged_common import load_mdlm
from pruning.calibration import materialize_ema
import dataloader


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(config) -> None:
    if "benchmark" not in config or config.benchmark.get("pruned_path", None) is None:
        raise RuntimeError(
            "Add +benchmark=pruned_eval and set benchmark.pruned_path=/path/file.pt"
        )

    model, tokenizer = load_mdlm(config)
    materialize_ema(model)

    artifact_path = Path(str(config.benchmark.pruned_path)).expanduser().resolve()
    artifact = torch.load(artifact_path, map_location="cpu", weights_only=False)
    model.backbone.load_state_dict(artifact["backbone_state_dict"], strict=True)
    if "noise_state_dict" in artifact:
        model.noise.load_state_dict(artifact["noise_state_dict"], strict=True)
    model.ema = None

    _, valid_loader = dataloader.get_dataloaders(
        config,
        tokenizer,
        skip_train=True,
        valid_seed=config.seed,
    )
    trainer = hydra.utils.instantiate(
        config.trainer,
        default_root_dir=str(Path.cwd()),
        callbacks=[],
        logger=False,
        strategy=hydra.utils.instantiate(config.strategy),
    )
    trainer.validate(model, valid_loader)


if __name__ == "__main__":
    main()
