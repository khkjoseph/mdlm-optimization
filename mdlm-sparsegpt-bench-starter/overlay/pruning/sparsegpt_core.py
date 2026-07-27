"""Minimal SparseGPT solver adapted for PyTorch ``nn.Linear`` layers.

Provenance
----------
This implementation follows the layer-wise Hessian accumulation and column-wise
error compensation algorithm from:

* IST-DASLab/sparsegpt, ``sparsegpt.py`` (Apache-2.0)
* Frantar and Alistarh, "SparseGPT: Massive Language Models Can Be Accurately
  Pruned in One-Shot", ICML 2023.

It is intentionally not a verbatim copy. Quantization, Conv2d, Hugging Face
Conv1D, global debug state, and unconditional CUDA calls were removed so the
solver can be used as a small MDLM adapter and tested on CPU.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
from typing import Any

import torch
import torch.nn as nn


@dataclass(frozen=True)
class PruneStats:
    """Measurements returned by one SparseGPT layer-pruning operation."""

    rows: int
    columns: int
    calibration_batches: int
    calibration_vectors: int
    target_sparsity: float
    actual_sparsity: float
    predicted_error: float
    elapsed_seconds: float
    damping: float
    pattern: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SparseGPTPruner:
    """Collect a Hessian approximation and prune one ``nn.Linear`` layer."""

    def __init__(self, layer: nn.Linear) -> None:
        if not isinstance(layer, nn.Linear):
            raise TypeError(
                "SparseGPTPruner currently supports torch.nn.Linear only; "
                f"received {type(layer)!r}."
            )
        if layer.weight.ndim != 2:
            raise ValueError("Expected a two-dimensional linear weight matrix.")

        self.layer = layer
        self.device = layer.weight.device
        self.rows, self.columns = layer.weight.shape
        self.hessian = torch.zeros(
            (self.columns, self.columns),
            device=self.device,
            dtype=torch.float32,
        )
        self.calibration_batches = 0
        self.calibration_vectors = 0

    @torch.no_grad()
    def add_batch(
        self,
        inputs: torch.Tensor,
        _outputs: torch.Tensor | None = None,
    ) -> None:
        """Accumulate ``2 X X^T / n`` from a linear layer's input vectors.

        ``inputs`` may have shape ``[features]``, ``[N, features]``, or
        ``[batch, sequence, features]``. All leading dimensions are interpreted
        as independent calibration vectors.
        """

        if not torch.is_tensor(inputs):
            raise TypeError("Linear-layer inputs must be a torch.Tensor.")
        if inputs.shape[-1] != self.columns:
            raise ValueError(
                f"Expected final input dimension {self.columns}, "
                f"received {inputs.shape[-1]}."
            )

        matrix = inputs.detach().reshape(-1, self.columns).to(
            device=self.device,
            dtype=torch.float32,
        )
        vectors = int(matrix.shape[0])
        if vectors == 0:
            return

        old_vectors = self.calibration_vectors
        new_vectors = old_vectors + vectors
        if old_vectors:
            self.hessian.mul_(old_vectors / new_vectors)

        scaled = matrix.t().contiguous()
        scaled.mul_(math.sqrt(2.0 / new_vectors))
        self.hessian.addmm_(scaled, scaled.t())

        self.calibration_batches += 1
        self.calibration_vectors = new_vectors

    @torch.no_grad()
    def prune(
        self,
        sparsity: float,
        *,
        prunen: int = 0,
        prunem: int = 0,
        blocksize: int = 128,
        percdamp: float = 0.01,
        cholesky_retries: int = 5,
    ) -> PruneStats:
        """Prune the layer and compensate retained columns.

        Args:
            sparsity: Unstructured zero fraction in ``[0, 1)``. Ignored when an
                ``N:M`` pattern is requested.
            prunen: Number of values pruned in every ``prunem`` group.
            prunem: Group width for semi-structured ``N:M`` pruning.
            blocksize: Number of input columns processed together.
            percdamp: Initial diagonal damping as a fraction of mean Hessian
                diagonal.
            cholesky_retries: Number of times to increase damping if Cholesky
                factorization fails.
        """

        if not 0.0 <= sparsity < 1.0:
            raise ValueError(f"sparsity must be in [0, 1); received {sparsity}.")
        if blocksize <= 0:
            raise ValueError("blocksize must be positive.")
        if percdamp < 0:
            raise ValueError("percdamp cannot be negative.")
        if (prunen == 0) != (prunem == 0):
            raise ValueError("prunen and prunem must both be zero or both nonzero.")
        if prunen:
            if not 0 < prunen < prunem:
                raise ValueError("N:M pruning requires 0 < N < M.")
            if self.columns % prunem != 0:
                raise ValueError(
                    f"Layer input width {self.columns} is not divisible by M={prunem}."
                )
        if self.calibration_batches == 0:
            raise RuntimeError("No calibration activations were collected.")

        started = time.perf_counter()
        original_dtype = self.layer.weight.dtype
        weights = self.layer.weight.detach().clone().to(torch.float32)
        hessian = self.hessian
        self.hessian = torch.empty(0, device=self.device)

        dead = torch.diag(hessian) == 0
        if dead.any():
            hessian[dead, dead] = 1.0
            weights[:, dead] = 0.0

        mean_diag = torch.mean(torch.diag(hessian)).item()
        base_damping = float(percdamp * mean_diag)
        diagonal = torch.arange(self.columns, device=self.device)

        # Work on a clone so failed factorizations do not repeatedly modify H.
        upper_inverse_factor: torch.Tensor | None = None
        used_damping = base_damping
        for attempt in range(max(1, cholesky_retries)):
            candidate = hessian.clone()
            used_damping = base_damping * (10.0**attempt)
            if used_damping == 0.0:
                used_damping = 1e-8 * (10.0**attempt)
            candidate[diagonal, diagonal] += used_damping
            try:
                lower = torch.linalg.cholesky(candidate)
                inverse = torch.cholesky_inverse(lower)
                upper_inverse_factor = torch.linalg.cholesky(inverse, upper=True)
                break
            except torch.linalg.LinAlgError:
                continue

        if upper_inverse_factor is None:
            raise RuntimeError(
                "SparseGPT Hessian remained non-positive-definite after "
                f"{cholesky_retries} damping attempts."
            )

        output = torch.zeros_like(weights)
        losses = torch.zeros(self.rows, device=self.device, dtype=torch.float32)

        for start in range(0, self.columns, blocksize):
            end = min(start + blocksize, self.columns)
            count = end - start

            block_weights = weights[:, start:end].clone()
            block_output = torch.zeros_like(block_weights)
            block_errors = torch.zeros_like(block_weights)
            block_losses = torch.zeros_like(block_weights)
            block_inverse = upper_inverse_factor[start:end, start:end]

            if prunen == 0:
                if sparsity == 0.0:
                    mask = torch.zeros_like(block_weights, dtype=torch.bool)
                else:
                    scores = block_weights.square() / torch.diag(
                        block_inverse
                    ).reshape(1, -1).square()
                    prune_count = int(scores.numel() * sparsity)
                    prune_count = min(max(prune_count, 1), scores.numel() - 1)
                    threshold = torch.kthvalue(scores.flatten(), prune_count).values
                    mask = scores <= threshold
            else:
                mask = torch.zeros_like(block_weights, dtype=torch.bool)

            for column in range(count):
                weight_column = block_weights[:, column]
                inverse_diagonal = block_inverse[column, column]

                if prunen and column % prunem == 0:
                    group_end = min(column + prunem, count)
                    if group_end - column != prunem:
                        raise RuntimeError(
                            "N:M group crossed a SparseGPT processing block. "
                            "Choose blocksize divisible by M."
                        )
                    group_scores = block_weights[:, column:group_end].square()
                    group_scores /= torch.diag(block_inverse)[
                        column:group_end
                    ].reshape(1, -1).square()
                    indices = torch.topk(
                        group_scores,
                        k=prunen,
                        dim=1,
                        largest=False,
                    ).indices
                    mask.scatter_(1, column + indices, True)

                quantized = weight_column.clone()
                quantized[mask[:, column]] = 0.0
                block_output[:, column] = quantized
                block_losses[:, column] = (
                    (weight_column - quantized).square()
                    / inverse_diagonal.square()
                )

                error = (weight_column - quantized) / inverse_diagonal
                block_weights[:, column:] -= error.unsqueeze(1).matmul(
                    block_inverse[column, column:].unsqueeze(0)
                )
                block_errors[:, column] = error

            output[:, start:end] = block_output
            losses += block_losses.sum(dim=1) / 2.0
            if end < self.columns:
                weights[:, end:] -= block_errors.matmul(
                    upper_inverse_factor[start:end, end:]
                )

        self.layer.weight.data.copy_(
            output.reshape_as(self.layer.weight).to(dtype=original_dtype)
        )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        actual_sparsity = float(
            (self.layer.weight == 0).sum().item() / self.layer.weight.numel()
        )
        pattern = f"{prunen}:{prunem}" if prunen else "unstructured"

        return PruneStats(
            rows=self.rows,
            columns=self.columns,
            calibration_batches=self.calibration_batches,
            calibration_vectors=self.calibration_vectors,
            target_sparsity=float(sparsity if not prunen else prunen / prunem),
            actual_sparsity=actual_sparsity,
            predicted_error=float(losses.sum().item()),
            elapsed_seconds=time.perf_counter() - started,
            damping=used_damping,
            pattern=pattern,
        )

    def free(self) -> None:
        """Release calibration statistics."""

        self.hessian = torch.empty(0, device=self.device)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
