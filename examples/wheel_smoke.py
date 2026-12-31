"""Install the exact distribution in an isolated venv and exercise it outside the checkout."""

import hashlib
import os
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

CHECK = """
import importlib.metadata
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import mifsift as ms

source = Path(ms.__file__).resolve()
print(ms.__version__, source, flush=True)
assert source.is_relative_to(Path(sys.prefix).resolve())
assert ms.__version__ == importlib.metadata.version("mifsift") == sys.argv[1]
assert all(getattr(ms, name) is not None for name in ms.__all__)
assert abs(ms.nearest_positive_tail(10,2,5)-7/9)<1e-12
rng=np.random.default_rng(42)
x=rng.normal(size=1600)
data=pd.DataFrame({"x":x, "noise":rng.normal(size=len(x)), "y":(x+rng.normal(size=len(x))>1.3).astype(int)})
assert "x" in ms.quick_select(data,"y")
assert len(ms.prior_information(data,"y",bins=8,target_prior=.1))==4
model=ms.auto_select(data,"y",effort="light",family_tournament="report")
assert "families" in model.family_tournament_
t = ms.calibrate_cutoff(np.linspace(0,1,1000), .01,confidence_level=.95, return_report=True)
assert t.status.item()=="ok" and t.violation_bound.item() <= .05
blocks=ms.audit_cutoff([0,1,0,1],[.1,.9,.2,1.],t.threshold.item(),blocks=[1,1,2,2],limit=.01)
assert len(blocks)==2 and not blocks.over_limit.any()
clock=pd.date_range("2026", periods=1000, freq="min")
cal=ms.adaptive_cutoff(np.zeros(1000),np.arange(1000),.01,time=clock,
                       available_at=clock,cutoffs=clock[[500,750]],audit_at=clock[-1])
assert cal.status.eq("ok").all() and cal.calibration_negatives.tolist()==[500,750]
assert cal.fp.tolist()==[250,249] and cal.recall.isna().all()
limits=ms.OperatingPolicy(.1,.05,objective="cost",fn_cost="loss")
op=ms.auto_select(data.assign(loss=5.),"y",effort="light",policy=limits)
assert "loss" not in op.required_features_ and len(op.operating_audit_)==1
assert op.operating_trials_.winner.sum()==1 and "Рабочий порог" in op.to_html()
best=ms.optimize_cutoff([0,1],[0.,1.],max_fpr=0.)
assert ms.decision_cost([0,1],[0.,1.],best.threshold.item()).total_cost.item()==0
known=np.arange(len(clock))%2
diag=ms.diagnose_drift(known,known,.5,time=clock,available_at=clock,
        cutoffs=clock[[500,750]],audit_at=clock[-1],max_fpr=.05,min_recall=.5)
assert diag.action.tolist()==["keep","keep"]
assert ms.information_loss([0,1],[0.,1.],independent_audit=True).bound.item()=="log"
data.to_csv("input.csv",index=False)
"""


def main():
    wheel = Path(sys.argv[1]).resolve(strict=True)
    digest = hashlib.sha256(wheel.read_bytes()).digest()
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "PIP_TARGET", "PIP_PREFIX", "PIP_USER")
    }
    env.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp).resolve()
        if cwd.is_relative_to(Path(__file__).resolve().parents[1]):
            raise RuntimeError("Run wheel validation outside the checkout")
        venv.create(cwd / "env", with_pip=True)
        py = cwd / "env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

        def run(*cmd):
            subprocess.run([py, "-I", *cmd], cwd=cwd, env=env, check=True)

        run("-m", "pip", "install", str(wheel))
        run("-m", "pip", "check")
        run("-c", CHECK, wheel.name.split("-")[1])
        run("-m", "mifsift", "--version")
        run("-m", "mifsift", "input.csv", "--target", "y", "--output", "report.html")
        assert "card-choice" in (cwd / "report.html").read_text(encoding="utf-8")
        run(
            "-m",
            "mifsift",
            "input.csv",
            "--target",
            "y",
            "--policy",
            '{"max_fpr":0.2,"min_recall":0.1}',
            "--output",
            "controlled.html",
        )
        assert "Рабочий порог" in (cwd / "controlled.html").read_text(encoding="utf-8")
    if hashlib.sha256(wheel.read_bytes()).digest() != digest:
        raise RuntimeError("Distribution changed during validation")
    print("Wheel verified", digest.hex())


if __name__ == "__main__":
    main()
