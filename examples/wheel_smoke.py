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
audit=ms.compare_alerts([1,0,None,None],[1]*4,[1,0,1,0],fn_cost=[20,2,1,9],
                        review_cost=1,fp_cost=1).set_index("metric")
assert audit.loc["total_cost",["delta_lower","delta_upper"]].tolist()==[-4,6]
known=np.arange(len(clock))%2
diag=ms.diagnose_drift(known,known,.5,time=clock,available_at=clock,
        cutoffs=clock[[500,750]],audit_at=clock[-1],max_fpr=.05,min_recall=.5)
assert diag.action.tolist()==["keep","keep"]
assert ms.information_loss([0,1],[0.,1.],independent_audit=True).bound.item()=="log"
names = ["xi", "cvm", "balanced_js", "iv", "oof_bins"]
ranking = ms.select(data, "y", method=names)
assert set(ranking.method) == set(names) and len(ranking)==10
stream = ms.select_stream(data, "y", method=["mi","binned_ap","binned_xi"])
assert len(stream)==6 and set(stream.method) <= set(ms.STREAM_METHODS)
events=pd.DataFrame({"client":[1,1,1],"t":clock[:3],"v":[1.,3.,5.]})
decay=ms.DecayFeatures("client","t","v",half_lives=["1min"],statistics=["mass"])
assert decay.fit_transform(events).iloc[:,0].tolist()==[0.,.5,.75]
assert decay.fit(events[:1]).partial_fit_transform(events[1:]).iloc[:,0].tolist()==[.5,.75]
from sklearn.base import clone
decay.fit(events[:2]).save_checkpoint("history.jsonl",position=2)
resumed=clone(decay).load_checkpoint("history.jsonl",position=2)
pd.testing.assert_frame_equal(resumed.partial_fit_transform(events[2:]),decay.transform(events[2:]),check_exact=True)
assert ms.allocate_alerts(range(1000),max_fpr=.01,max_prevalence=.1).alert.sum()==9
assert ms.allocate_alerts([.8,.7,.7,.1],max_alerts=2,return_mask=True).tolist()==[True,False,False,False]
fs=ms.auto_select(data,"y",generation="off",positive_label=1,effort="light")
batch=data.drop(columns="y")
fs.validate_input(batch, strict=True)
plan=ms.FeaturePlan(fs.export_plan().to_json())
pd.testing.assert_frame_equal(plan.transform(batch),fs.transform(batch))
from sklearn.linear_model import LogisticRegression
path=ms.reduction_path(data,"y",estimator=LogisticRegression(),max_ap_loss=.005)
assert path.report_.selected.sum()==1 and len(path.audit_)==1
assert list(path.transform(batch))==path.selected_features_
data.to_csv("input.csv",index=False)
batch.to_csv("future.csv",index=False)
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
        run(str(Path(__file__).with_name("production.py").resolve(strict=True)))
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
        run(
            "-m",
            "mifsift",
            "input.csv",
            "--target",
            "y",
            "--positive-label",
            "1",
            "--generation",
            "off",
            "--export-plan",
            "features.json",
            "--output",
            "fit.html",
        )
        run(
            "-m",
            "mifsift",
            "future.csv",
            "--apply-plan",
            "features.json",
            "--batch-size",
            "97",
            "--output",
            "replay.csv",
        )
        run(
            "-c",
            "import pandas as pd, mifsift as ms\n"
            "plan = ms.FeaturePlan.load('features.json')\n"
            "want = plan.transform(pd.read_csv('future.csv'))\n"
            "pd.testing.assert_frame_equal(want, pd.read_csv('replay.csv'))\n",
        )
    if hashlib.sha256(wheel.read_bytes()).digest() != digest:
        raise RuntimeError("Distribution changed during validation")
    print("Wheel verified", digest.hex())


if __name__ == "__main__":
    main()
