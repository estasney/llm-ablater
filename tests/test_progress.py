import pytest
import torch

from llm_ablater.progress import GpuMemory, MemoryUsage, describe_memory, format_duration, read_memory_usage


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0.0, "0s"), (28.4, "28s"), (59.6, "1m 0s"), (2727.0, "45m 27s"), (3725.0, "1h 2m")],
)
def test_duration_shows_its_two_largest_units(*, seconds: float, expected: str) -> None:
    """
    Arrange: duration in seconds.
    Act: format.
    Assert: rounds to whole seconds. Shows hours and minutes, minutes and seconds, or seconds alone.
    """
    actual = format_duration(seconds)

    assert actual == expected, f"Got {actual!r}."


@pytest.mark.parametrize(("resident", "resident_text"), [(2**30, "1.00"), (2_717_908_992, "2.53")])
@pytest.mark.parametrize(
    ("gpu", "gpu_lines"),
    [
        (None, []),
        (
            GpuMemory(allocated=3_403_830_067, reserved=6_839_839_293),
            ["Allocated GPU VRAM: 3.17 GB", "Reserved GPU VRAM: 6.37 GB"],
        ),
    ],
)
def test_memory_shows_resident_ram_and_gpu_vram_when_present(
    *, resident: int, resident_text: str, gpu: GpuMemory | None, gpu_lines: list[str]
) -> None:
    """
    Arrange: memory usage in bytes, with or without a GPU.
    Act: describe.
    Assert: one line per figure in GB with two decimals. GPU lines only with a GPU.
    """
    actual = describe_memory(MemoryUsage(resident=resident, gpu=gpu))

    assert actual == [f"Resident system RAM: {resident_text} GB", *gpu_lines], f"Got {actual}."


def test_memory_usage_reads_this_process_and_gpu_only_when_available() -> None:
    """
    Arrange: this process.
    Act: read memory usage.
    Assert: resident memory is above zero. GPU memory is present only when CUDA is available.
    """
    actual = read_memory_usage()

    assert actual.resident > 0, f"Got {actual}."
    assert (actual.gpu is not None) == torch.cuda.is_available(), f"Got {actual}."
