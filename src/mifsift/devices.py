"""Logical devices visible to this process. No changes to the process environment."""

from __future__ import annotations

import re
import sys
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from functools import wraps
from importlib.util import find_spec


def torch_module():
    if find_spec("torch") is None:
        raise ImportError("Install mifsift[torch] to use PyTorch acceleration or neural methods")
    import torch

    return torch


def validate_device(request):
    if not isinstance(request, str) or not re.fullmatch(
        r"auto|cpu|mps|cuda(?::[0-9]+(?:,[0-9]+)*)?", request
    ):
        raise ValueError("device must be auto, cpu, mps, cuda or cuda:0,2 (logical indices)")
    if ":" in request:
        ids = [int(x) for x in request.partition(":")[2].split(",")]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate CUDA device index")


def _cuda(request, count):
    if count <= 0:
        raise RuntimeError(
            "CUDA is unavailable. Use device='cpu' or install a CUDA-enabled backend"
        )
    ids = range(count) if ":" not in request else map(int, request.partition(":")[2].split(","))
    result = []
    for i in ids:
        if i >= count:
            raise ValueError(f"CUDA index {i} out of range for {count} visible device(s)")
        result.append(f"cuda:{i}")
    return tuple(result)


def resolve(device, neural=False):
    """Return a tuple of logical CUDA devices, or the string cpu/mps."""
    validate_device(device)
    if device == "cpu" or (device == "auto" and find_spec("torch") is None and not neural):
        return "cpu"
    torch = torch_module()
    if device != "mps":
        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if count or device.startswith("cuda"):
            return _cuda(device, count)
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    if device == "mps":
        raise RuntimeError("Apple MPS is unavailable. Use device='cpu'")
    return "cpu"


def cat_device(device):
    validate_device(device)
    if device in ("cpu", "mps") or (device == "auto" and sys.platform == "darwin"):
        return "cpu"
    from catboost.utils import get_gpu_device_count

    count = get_gpu_device_count()
    if not count and device == "auto":
        return "cpu"
    return _cuda(device, count)


def cat_params(plan):
    if plan == "cpu":
        return {"task_type": "CPU"}
    return {"task_type": "GPU", "devices": ":".join(dev.split(":")[1] for dev in plan)}


def describe(plan):
    if isinstance(plan, tuple):
        return {
            "device": "cuda",
            "device_ids": ",".join(d.split(":")[1] for d in plan),
            "gpu_count": len(plan),
        }
    return {"device": plan, "device_ids": "", "gpu_count": int(plan == "mps")}


def device_info(device="auto"):
    """Inspect plans for installed backends without starting training."""
    validate_device(device)
    plans = {"sklearn": describe("cpu")}
    for package, resolver in (("torch", resolve), ("catboost", cat_device)):
        plans[package] = None if find_spec(package) is None else describe(resolver(device))
    return plans


# One pool per public selection call. Threads and their CUDA contexts are reused across
# columns/steps and closed even when a worker raises. CPU and MPS need no worker.
_pool = ContextVar("mifsift_pool", default=None)


def row_workers(func):
    @wraps(func)
    def run(*args, **kwargs):
        cache = {}
        token = _pool.set(cache)
        try:
            return func(*args, **kwargs)
        finally:
            _pool.reset(token)
            for pool in cache.values():
                pool.shutdown(wait=True)

    return run


def map_rows(plan, n, fn):
    """Evaluate fn(device, slice) on disjoint contiguous views, reduce in plan order."""
    if not isinstance(plan, tuple):
        return [fn(plan, slice(0, n))]
    size = min(len(plan), n)
    if size <= 1:
        return [fn(plan[0], slice(0, n))]

    def apply(i):
        return fn(plan[i], slice(n * i // size, n * (i + 1) // size))

    cache = _pool.get()
    if cache is None:
        with ThreadPoolExecutor(max_workers=size) as pool:
            return list(pool.map(apply, range(size)))
    if plan not in cache:
        cache[plan] = ThreadPoolExecutor(max_workers=len(plan), thread_name_prefix="mifsift")
    return list(cache[plan].map(apply, range(size)))
