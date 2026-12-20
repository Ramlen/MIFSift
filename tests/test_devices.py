from types import SimpleNamespace

import numpy as np
import pytest

from mifsift import device_info, devices, select
from mifsift.backend import bucketize, reduce_bins


@pytest.mark.parametrize("device", ["gpu", "cuda:", "cuda:-1", "cuda:0,0", "cuda:1,", None, 1])
def test_bad_request(device):
    with pytest.raises(ValueError):
        select([[1], [2]], [0, 1], device=device)


def test_discovery(monkeypatch):
    state = {"count": 4, "mps": True}
    fake = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: bool(state["count"]), device_count=lambda: state["count"]
        ),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: state["mps"])),
    )
    monkeypatch.setattr(devices, "torch_module", lambda: fake)
    monkeypatch.setattr(devices, "find_spec", lambda name: name == "torch" or None)
    all_devices = devices.resolve("auto")
    assert all_devices == ("cuda:0", "cuda:1", "cuda:2", "cuda:3")
    assert devices.resolve("cuda") == all_devices
    assert device_info()["torch"]["gpu_count"] == 4
    assert devices.cat_params(devices.resolve("cuda:2,0")) == {"task_type": "GPU", "devices": "2:0"}
    assert devices.resolve("mps") == "mps"
    with pytest.raises(ValueError, match="visible"):
        devices.resolve("cuda:4")
    state["count"] = 0
    assert devices.resolve("auto") == "mps"
    with pytest.raises(RuntimeError, match="CUDA"):
        devices.resolve("cuda")
    state["mps"] = False
    assert devices.resolve("auto") == "cpu"
    with pytest.raises(RuntimeError, match="MPS"):
        devices.resolve("mps")
    monkeypatch.setattr(devices, "find_spec", lambda name: None)
    assert device_info()["torch"] is None
    assert devices.resolve("auto") == "cpu"


def test_cat_device_without_torch(monkeypatch):
    utils = pytest.importorskip("catboost.utils")
    monkeypatch.setattr(devices, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(devices, "find_spec", lambda name: name == "catboost" or None)
    monkeypatch.setattr(utils, "get_gpu_device_count", lambda: 3)
    assert device_info()["catboost"] == dict(device="cuda", device_ids="0,1,2", gpu_count=3)
    monkeypatch.setattr(utils, "get_gpu_device_count", lambda: 0)
    assert devices.cat_device("auto") == "cpu"
    with pytest.raises(RuntimeError, match="CUDA"):
        devices.cat_device("cuda")


@pytest.mark.parametrize("n", [1, 2, 1003])
@devices.row_workers
def test_same_reductions_across_partitions(n):
    plan = ("cpu",) * 5
    rng = np.random.default_rng(42)
    a = rng.normal(size=n)
    a[::9] = np.nan
    edges = np.array([-1.0, 0.0, 1.0])
    np.testing.assert_array_equal(bucketize(a, edges, 29, plan), bucketize(a, edges, 29, "cpu"))
    x = rng.integers(0, 9, (3, n), dtype=np.uint8)
    ctx = rng.integers(0, 6, n)
    for weight in [None, rng.normal(size=n)]:

        def hist(device, weight=weight):
            return reduce_bins(x, 9, 23, device, context=ctx, levels=6, weights=weight)

        np.testing.assert_allclose(hist(plan), hist("cpu"), atol=1e-12)


def test_worker_failure_cleanup():
    @devices.row_workers
    def fail():
        def worker(device, sl):
            raise ArithmeticError("worker failed")

        devices.map_rows(("cpu", "cpu"), 5, worker)

    with pytest.raises(ArithmeticError, match="worker failed"):
        fail()
    assert devices._pool.get() is None


def test_cpu_report():
    out = select([[1], [2], [3], [4]], [0, 1, 0, 1], device="cpu", method=["mi", "raw_ap"])
    assert out.device.eq("cpu").all() and out.gpu_count.eq(0).all() and out.device_ids.eq("").all()
