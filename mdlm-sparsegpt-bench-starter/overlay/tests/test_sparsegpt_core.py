from __future__ import annotations

import torch
import torch.nn as nn

from pruning.sparsegpt_core import SparseGPTPruner


def _calibrate(pruner: SparseGPTPruner, features: int) -> None:
    torch.manual_seed(0)
    for _ in range(4):
        inputs = torch.randn(3, 11, features)
        pruner.add_batch(inputs)


def test_zero_sparsity_is_identity() -> None:
    torch.manual_seed(1)
    layer = nn.Linear(16, 8, bias=False)
    original = layer.weight.detach().clone()
    pruner = SparseGPTPruner(layer)
    _calibrate(pruner, 16)
    stats = pruner.prune(0.0)
    torch.testing.assert_close(layer.weight, original)
    assert stats.actual_sparsity == float((original == 0).sum() / original.numel())


def test_unstructured_sparsity_is_close_to_target() -> None:
    torch.manual_seed(2)
    layer = nn.Linear(32, 12, bias=False)
    pruner = SparseGPTPruner(layer)
    _calibrate(pruner, 32)
    stats = pruner.prune(0.5, blocksize=16)
    assert 0.45 <= stats.actual_sparsity <= 0.55
    assert torch.isfinite(layer.weight).all()


def test_2_to_4_pattern() -> None:
    torch.manual_seed(3)
    layer = nn.Linear(16, 6, bias=False)
    pruner = SparseGPTPruner(layer)
    _calibrate(pruner, 16)
    pruner.prune(0.5, prunen=2, prunem=4, blocksize=8)
    grouped = layer.weight.detach().reshape(layer.out_features, -1, 4)
    zeros_per_group = (grouped == 0).sum(dim=-1)
    assert torch.equal(zeros_per_group, torch.full_like(zeros_per_group, 2))
