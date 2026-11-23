"""Output routing, immutable inputs and cluster-level uncertainty."""

import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE))
OUT = Path(os.environ.get("PAPER_OBS_OUT", HERE))
MET = BASE / "results/metrics"
OLD = BASE / "results/baseline_reanalysis"
MAN = BASE / "results/manifests_20261122/sessions.jsonl"
COMM = next(BASE.parent.glob("acoustic-spatial-linguistic*/results/recovery_20261116/community_test"))
SEED = 20261123
FOLDERS = [
    "00_inventory",
    "01_failure_landscape",
    "02_speaker_coverage",
    "03_spatial_effectiveness",
    "04_channel_ablation",
    "05_model_complementarity",
    "06_recoverability",
    "07_compute_tradeoff",
    "08_case_studies",
    "figures_main",
    "figures_supplementary",
    "tables",
    "observation_report",
    "reproduction",
]
for name in FOLDERS:
    (OUT / name).mkdir(parents=True, exist_ok=True)


def read(p):
    return json.loads(Path(p).read_text())


def lines(p):
    with Path(p).open() as f:
        return [json.loads(row) for row in f]


def save(frame, name):
    p = OUT / name
    frame.to_csv(
        p, index=False, compression={"method": "gzip", "mtime": 0} if str(p).endswith(".gz") else None
    )


def js(value, name):
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ratio(g, n, d=None, cluster="group"):
    q = pd.DataFrame(
        {"g": g[cluster], "n": g[n].astype(float), "d": g[d].astype(float) if d else np.ones(len(g))}
    )
    t = q.groupby("g")[["n", "d"]].sum().to_numpy()
    if not len(t) or t[:, 1].sum() == 0:
        return dict(n=len(q), clusters=len(t), value=np.nan, lo=np.nan, hi=np.nan)
    point = t[:, 0].sum() / t[:, 1].sum()
    boot = np.random.default_rng(SEED).integers(0, len(t), (2000, len(t)))
    vals = t[boot].sum(axis=1)
    ci = (
        np.quantile(vals[vals[:, 1] > 0, 0] / vals[vals[:, 1] > 0, 1], [0.025, 0.975])
        if len(t) > 1
        else [np.nan, np.nan]
    )
    return dict(n=len(q), clusters=len(t), value=point, lo=ci[0], hi=ci[1])
