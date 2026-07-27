#!/usr/bin/env python
"""Load an MDLM checkpoint and list candidate linear layers."""

from __future__ import annotations

import hydra
import torch.nn as nn

from _merged_common import load_mdlm


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(config) -> None:
    model, _ = load_mdlm(config)
    print(f"Diffusion model: {type(model).__module__}.{type(model).__name__}")
    print(f"Backbone:        {type(model.backbone).__module__}.{type(model.backbone).__name__}")
    print(f"Has native blocks: {hasattr(model.backbone, 'blocks')}")
    print("\nLinear layers")
    print("-" * 110)
    count = 0
    for name, module in model.backbone.named_modules():
        if isinstance(module, nn.Linear):
            print(
                f"{name:72s} {module.in_features:7d} -> {module.out_features:7d} "
                f"{str(module.weight.dtype):16s} {module.weight.device}"
            )
            count += 1
    print("-" * 110)
    print(f"Total nn.Linear layers: {count}")


if __name__ == "__main__":
    main()
