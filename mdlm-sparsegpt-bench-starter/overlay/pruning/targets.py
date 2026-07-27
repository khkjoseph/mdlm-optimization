"""Linear-layer discovery and MDLM target selection."""

from __future__ import annotations

import re
from typing import Iterable

import torch.nn as nn


NATIVE_DIT_TARGET_NAMES = ("attn_qkv", "attn_out", "mlp.0", "mlp.2")


def find_linear_layers(module: nn.Module, prefix: str = "") -> dict[str, nn.Linear]:
    """Return every nested ``nn.Linear`` using stable dotted names."""

    found: dict[str, nn.Linear] = {}
    if isinstance(module, nn.Linear):
        return {prefix: module}
    for child_name, child in module.named_children():
        name = f"{prefix}.{child_name}" if prefix else child_name
        found.update(find_linear_layers(child, name))
    return found


def select_native_dit_block_targets(
    block: nn.Module,
    names: Iterable[str] = NATIVE_DIT_TARGET_NAMES,
) -> dict[str, nn.Linear]:
    all_linears = find_linear_layers(block)
    requested = tuple(names)
    selected = {name: all_linears[name] for name in requested if name in all_linears}
    missing = [name for name in requested if name not in selected]
    if missing:
        raise RuntimeError(
            "Native MDLM block does not expose expected linear layers: "
            + ", ".join(missing)
        )
    return selected


def select_linears_by_regex(
    module: nn.Module,
    *,
    include: str,
    exclude: str | None = None,
    max_layers: int | None = None,
) -> dict[str, nn.Linear]:
    include_re = re.compile(include)
    exclude_re = re.compile(exclude) if exclude else None
    selected: dict[str, nn.Linear] = {}
    for name, layer in find_linear_layers(module).items():
        if not include_re.search(name):
            continue
        if exclude_re and exclude_re.search(name):
            continue
        selected[name] = layer
        if max_layers is not None and len(selected) >= max_layers:
            break
    if not selected:
        raise RuntimeError(
            f"No nn.Linear module matched include={include!r}, exclude={exclude!r}."
        )
    return selected
