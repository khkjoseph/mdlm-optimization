"""Shared loading helpers for merged-repository scripts."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import dataloader  # noqa: E402
import main as mdlm_main  # noqa: E402


def load_mdlm(config: Any) -> tuple[Any, Any]:
    tokenizer = dataloader.get_tokenizer(config)
    model = mdlm_main._load_from_checkpoint(config=config, tokenizer=tokenizer)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    return model, tokenizer


def load_calibration_dataloader(config: Any, tokenizer: Any):
    train_loader, _ = dataloader.get_dataloaders(config, tokenizer)
    return train_loader
