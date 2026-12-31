"""Process-visible capacity. These probes never change the caller's environment."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from time import monotonic

from .devices import describe, resolve, torch_module

_MIB = 1024**2


def _read(path):
    try:
        return path.read_text().strip()
    except (OSError, UnicodeError):
        return ""


def _num(path):
    value = _read(path)
    return int(value) if value.isdecimal() else None


def _groups(root=Path("/sys/fs/cgroup")):
    yield root
    for line in _read(Path("/proc/self/cgroup")).splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3 or ".." in Path(parts[2]).parts:
            continue
        prefix = parts[1].split(",")[0]
        if prefix not in ("cpu", "memory", ""):
            continue
        base = root / prefix
        folder = base / parts[2].lstrip("/")
        while folder != root:
            yield folder
            folder = folder.parent


def _limits(groups):
    cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    if hasattr(os, "sched_getaffinity"):
        try:
            cpus = min(cpus, len(os.sched_getaffinity(0)))
        except OSError:
            pass
    available = []
    for folder in groups:
        pair = _read(folder / "cpu.max").split()
        if len(pair) == 2:
            quota, period = (int(x) if x.isdecimal() else None for x in pair)
        else:
            quota, period = _num(folder / "cpu.cfs_quota_us"), _num(folder / "cpu.cfs_period_us")
        if quota and period:
            cpus = min(cpus, max(1, quota // period))
        for name, usage in (
            ("memory.max", "memory.current"),
            ("memory.high", "memory.current"),
            ("memory.limit_in_bytes", "memory.usage_in_bytes"),
        ):
            limit = _num(folder / name)
            if limit is not None:
                used = _num(folder / usage)
                if used is not None:
                    available.append(max(0, limit - used))
    return max(1, cpus), available


@lru_cache(maxsize=1)
def _mac_snapshot(slot):
    # Avoid spawning vm_stat repeatedly inside one selection stage.
    return subprocess.check_output(["/usr/bin/vm_stat"], text=True, timeout=1)


def _physical():
    match = re.search(r"^MemAvailable:\s*(\d+)", _read(Path("/proc/meminfo")), re.M)
    if match:
        return int(match[1]) * 1024
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except (ImportError, OSError, RuntimeError):
        pass
    try:
        if sys.platform == "darwin":
            stat = _mac_snapshot(int(monotonic() * 8))
            pages = re.findall(r"Pages (?:free|inactive|speculative):\s*(\d+)", stat)
            if pages:
                return sum(map(int, pages)) * os.sysconf("SC_PAGE_SIZE")
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError, subprocess.SubprocessError):
        return 1024 * _MIB


def _capacity():
    cores, caps = _limits(_groups() if sys.platform.startswith("linux") else ())
    available = max(0, min([_physical(), *caps]))
    return cores, available, max(1, available // 3)


def memory_budget():
    """Conservative budget for additional working buffers in bytes."""
    return _capacity()[2]


def resource_info(device="auto"):
    """Inspect host constraints and free CUDA memory without modifying thread settings."""
    cores, available, budget = _capacity()
    plan = resolve(device)
    free = []
    if isinstance(plan, tuple):
        for card in plan:
            try:
                free.append(int(torch_module().cuda.mem_get_info(card)[0]))
            except (RuntimeError, OSError, AttributeError):
                free.append(0)
    return {
        **describe(plan),
        "cpu_count": cores,
        "memory_available_bytes": available,
        "memory_budget_bytes": budget,
        "gpu_free_bytes": free,
    }


def automatic_resources(cells):
    # The import and transfer costs dominate small CPU-sized tasks. A caller
    # can always query all installed accelerators using resource_info().
    small = cells < 8_000_000 and "torch" not in sys.modules
    no_driver = sys.platform.startswith("linux") and not any(
        Path(p).exists() for p in ("/dev/nvidiactl", "/dev/kfd", "/dev/dxg")
    )
    probe = not no_driver and not (small and sys.platform == "darwin")
    info = resource_info("auto" if probe else "cpu")
    info["accelerator_probe"] = probe
    return info


def worker_count(info, cells, *, training_rows=None):
    """Bound parallelism by task size, CPU quota and explicit OpenMP caps."""
    cap = os.environ.get("OMP_NUM_THREADS", "")
    useful = 1 + cells // 500000
    if training_rows is not None:
        # A probe sees a narrow subset, even when the input table is very wide.
        # Small tree fits spend more time on scheduling than on histogram work.
        # Narrow, short batches rarely amortize parallel histogram builds.
        single = training_rows < 16384 or (training_rows < 24576 and cells < 524288)
        useful = 1 if single else min(6, max(useful, 1 + training_rows // 10000))
    return max(
        1,
        min(
            info["cpu_count"],
            int(cap) if cap.isdecimal() else info["cpu_count"],
            useful,
        ),
    )
