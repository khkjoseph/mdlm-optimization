"""Sparsity verification and result serialization."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn as nn

from .targets import find_linear_layers


def tensor_sparsity(tensor: torch.Tensor) -> float:
    if tensor.numel() == 0:
        return 0.0
    return float((tensor == 0).sum().item() / tensor.numel())


def linear_sparsity_report(module: nn.Module) -> list[dict[str, Any]]:
    report: list[dict[str, Any]] = []
    for name, layer in find_linear_layers(module).items():
        report.append(
            {
                "module_name": name,
                "rows": int(layer.weight.shape[0]),
                "columns": int(layer.weight.shape[1]),
                "parameters": int(layer.weight.numel()),
                "zero_parameters": int((layer.weight == 0).sum().item()),
                "sparsity": tensor_sparsity(layer.weight),
                "dtype": str(layer.weight.dtype),
                "device": str(layer.weight.device),
            }
        )
    return report


def weighted_linear_sparsity(report: Iterable[dict[str, Any]]) -> float:
    rows = list(report)
    total = sum(int(row["parameters"]) for row in rows)
    zeros = sum(int(row["zero_parameters"]) for row in rows)
    return float(zeros / total) if total else 0.0


def write_json(path: str | Path, payload: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        output.write_text("", encoding="utf-8")
        return
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
