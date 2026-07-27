"""Construct MDLM diffusion-corrupted calibration batches.

The corruption equations mirror ``Diffusion._sample_t``,
``Diffusion._forward_pass_diffusion``, and ``Diffusion.q_xt`` from the upstream
MDLM repository. They live here rather than patching ``diffusion.py`` so the
first integration remains a reversible overlay.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
from typing import Any, Iterable, Iterator

import torch


@dataclass(frozen=True)
class DiffusionCalibrationBatch:
    x0: torch.Tensor
    xt: torch.Tensor
    conditioning: torch.Tensor
    timestep: torch.Tensor
    move_chance: torch.Tensor


def extract_input_ids(batch: Any) -> torch.Tensor:
    """Extract token IDs from common MDLM/PyTorch dataloader batch formats."""

    if torch.is_tensor(batch):
        return batch
    if isinstance(batch, dict):
        if "input_ids" not in batch:
            raise KeyError("Calibration batch dictionary has no 'input_ids' key.")
        return batch["input_ids"]
    if isinstance(batch, (list, tuple)) and batch:
        if torch.is_tensor(batch[0]):
            return batch[0]
    raise TypeError(f"Unsupported calibration batch type: {type(batch)!r}")


def _choose_timestep(
    model: Any,
    batch_size: int,
    device: torch.device,
    mode: str,
    fixed_t: float | None,
) -> torch.Tensor:
    if fixed_t is not None:
        if not 0.0 <= fixed_t <= 1.0:
            raise ValueError("fixed_t must be in [0, 1].")
        return torch.full((batch_size,), fixed_t, device=device)

    if mode == "uniform":
        return model._sample_t(batch_size, device)
    if mode == "low":
        return torch.empty(batch_size, device=device).uniform_(0.05, 0.25)
    if mode == "middle":
        return torch.empty(batch_size, device=device).uniform_(0.40, 0.60)
    if mode == "high":
        return torch.empty(batch_size, device=device).uniform_(0.75, 0.95)
    raise ValueError(
        "timestep mode must be one of: uniform, low, middle, high."
    )


@torch.no_grad()
def make_diffusion_calibration_batch(
    model: Any,
    x0: torch.Tensor,
    *,
    timestep_mode: str = "uniform",
    fixed_t: float | None = None,
) -> DiffusionCalibrationBatch:
    """Create ``x_t`` and denoiser conditioning using MDLM's own modules."""

    if x0.ndim != 2:
        raise ValueError(f"Expected token IDs [batch, sequence], got {x0.shape}.")

    timestep = _choose_timestep(
        model,
        batch_size=x0.shape[0],
        device=x0.device,
        mode=timestep_mode,
        fixed_t=fixed_t,
    )

    if model.T > 0:
        timestep = (timestep * model.T).to(torch.int64)
        timestep = timestep / model.T
        timestep = timestep + (1.0 / model.T)

    if model.change_of_variables:
        conditioning = timestep[:, None]
        f_t = torch.log1p(-torch.exp(-model.noise.sigma_max))
        f_0 = torch.log1p(-torch.exp(-model.noise.sigma_min))
        move_chance = torch.exp(f_0 + timestep * (f_t - f_0))[:, None]
    else:
        sigma, _ = model.noise(timestep)
        conditioning = sigma[:, None]
        move_chance = 1.0 - torch.exp(-sigma[:, None])

    xt = model.q_xt(x0, move_chance)
    return DiffusionCalibrationBatch(
        x0=x0,
        xt=xt,
        conditioning=conditioning,
        timestep=timestep,
        move_chance=move_chance,
    )


@torch.no_grad()
def collect_calibration_batches(
    model: Any,
    dataloader: Iterable[Any],
    *,
    num_batches: int,
    device: torch.device,
    sequence_length: int | None = None,
    timestep_mode: str = "uniform",
    fixed_t: float | None = None,
) -> list[DiffusionCalibrationBatch]:
    if num_batches <= 0:
        raise ValueError("num_batches must be positive.")

    collected: list[DiffusionCalibrationBatch] = []
    for batch in itertools.islice(iter(dataloader), num_batches):
        x0 = extract_input_ids(batch).to(device=device, dtype=torch.long)
        if sequence_length is not None:
            x0 = x0[:, :sequence_length]
        collected.append(
            make_diffusion_calibration_batch(
                model,
                x0,
                timestep_mode=timestep_mode,
                fixed_t=fixed_t,
            )
        )

    if len(collected) != num_batches:
        raise RuntimeError(
            f"Requested {num_batches} calibration batches but obtained "
            f"{len(collected)}."
        )
    return collected


@torch.no_grad()
def materialize_ema(model: Any) -> bool:
    """Copy MDLM EMA weights into the live model once, then disable swapping."""

    if getattr(model, "ema", None) is None:
        return False

    parameters = itertools.chain(
        model.backbone.parameters(),
        model.noise.parameters(),
    )
    model.ema.copy_to(parameters)
    model.ema = None
    return True
