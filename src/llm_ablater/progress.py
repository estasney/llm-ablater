from dataclasses import dataclass
from typing import assert_never

import psutil
import torch


@dataclass(frozen=True)
class GpuMemory:
    allocated: int
    reserved: int


@dataclass(frozen=True)
class MemoryUsage:
    resident: int
    gpu: GpuMemory | None


def read_memory_usage() -> MemoryUsage:
    resident = psutil.Process().memory_info().rss
    if not torch.cuda.is_available():
        return MemoryUsage(resident=resident, gpu=None)
    devices = range(torch.cuda.device_count())
    return MemoryUsage(
        resident=resident,
        gpu=GpuMemory(
            allocated=sum(torch.cuda.memory_allocated(device) for device in devices),
            reserved=sum(torch.cuda.memory_reserved(device) for device in devices),
        ),
    )


def format_duration(seconds: float) -> str:
    hours, rest = divmod(round(seconds), 3600)
    minutes, remainder = divmod(rest, 60)
    if hours > 0:
        return f"{hours}h {minutes}m"
    if minutes > 0:
        return f"{minutes}m {remainder}s"
    return f"{remainder}s"


def describe_memory(usage: MemoryUsage) -> list[str]:
    resident = f"Resident system RAM: {usage.resident / 1024**3:.2f} GB"
    match usage.gpu:
        case GpuMemory(allocated=allocated, reserved=reserved):
            return [
                resident,
                f"Allocated GPU VRAM: {allocated / 1024**3:.2f} GB",
                f"Reserved GPU VRAM: {reserved / 1024**3:.2f} GB",
            ]
        case None:
            return [resident]
        case unknown:
            assert_never(unknown)
