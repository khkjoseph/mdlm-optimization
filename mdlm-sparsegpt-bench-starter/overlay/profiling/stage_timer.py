"""CPU/CUDA stage timing with peak allocated-memory recording."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Iterator

import torch


@dataclass(frozen=True)
class StageMeasurement:
    name: str
    cpu_seconds: float
    cuda_milliseconds: float | None
    peak_cuda_bytes: int | None


class StageTimer:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.measurements: list[StageMeasurement] = []

    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        use_cuda = self.device.type == "cuda"
        if use_cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        else:
            start_event = end_event = None

        started = time.perf_counter()
        try:
            yield
        finally:
            cpu_seconds = time.perf_counter() - started
            cuda_ms: float | None = None
            peak_bytes: int | None = None
            if use_cuda and start_event is not None and end_event is not None:
                end_event.record()
                torch.cuda.synchronize(self.device)
                cuda_ms = float(start_event.elapsed_time(end_event))
                peak_bytes = int(torch.cuda.max_memory_allocated(self.device))
            self.measurements.append(
                StageMeasurement(
                    name=name,
                    cpu_seconds=cpu_seconds,
                    cuda_milliseconds=cuda_ms,
                    peak_cuda_bytes=peak_bytes,
                )
            )

    def to_dicts(self) -> list[dict[str, object]]:
        return [asdict(item) for item in self.measurements]

    def write_json(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(self.to_dicts(), indent=2),
            encoding="utf-8",
        )
