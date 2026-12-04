"""Writes docs/results/cate/, the seed-42 CATE outputs behind the brief's CATE diagnostics figure
(the out-of-sample learner scatter, the decile calibration table and the uplift curve).
It reruns the causal step of `python -m demand_uplift report --seed 42` with the same settings.

Run from the repository root (about 4 minutes):  python docs/brief/export_cate_data.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from demand_uplift.causal import run_causal
from demand_uplift.data import generate

OUT = ROOT / "docs" / "results" / "cate"
OUT.mkdir(parents=True, exist_ok=True)
ca = run_causal(generate(8, 5, 1095, 42), n_folds=5, iters=100, forest_trees=100,
                use_dowhy=False, seed=0, nuisance="fixed")
best = ca.best_learner
sub = ca.cate.sample(n=min(4000, len(ca.cate)), random_state=0)  # same sample as report.fig_causal
pd.DataFrame({"true_tau": sub["true_tau"].to_numpy(), "pred": sub[best].to_numpy()}).to_csv(
    OUT / "cate_scatter.csv", index=False)
ca.calibration.to_csv(OUT / "cate_calibration.csv", index=False)
u = ca.uplift
curve = pd.DataFrame({"q": u["q"], "model": u["model"], "oracle": u["oracle"], "random": u["random"]})
keep = np.unique(np.r_[np.linspace(0, len(curve) - 1, 501).round().astype(int)])  # plot resolution
curve.iloc[keep].to_csv(OUT / "uplift_curve.csv", index=False)
meta = {"best_learner": best, "uplift_learner": u["learner"], "seed": 42, "folds": 5,
        "iters": 100, "trees": 100,
        "note": "uplift_curve.csv keeps 501 evenly spaced points of the full curve"}
(OUT / "cate_meta.json").write_text(json.dumps(meta, indent=2))
print(ca.calibration.round(3).to_string())
