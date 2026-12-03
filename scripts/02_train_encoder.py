"""Train the encoder on TRAIN-split pixels (val for early stopping). Labels are not used.

Writes runs/<timestamp>/best.pt, history.csv, summary.json.
"""
import _bootstrap  # noqa: F401
import os
from datetime import datetime

import pandas as pd

from src.config import load_config
from src.data import load_monthly
from src.train import fit

cfg = load_config()
d = cfg["data"]
point_id, X, M = load_monthly(d["samples_dir"], d["bands"], d["n_months"])
split = pd.read_parquet(cfg["splits"]["path"]).set_index("point_id").loc[point_id, "split"].to_numpy()
tr, va = split == "train", split == "val"

run_dir = os.path.join(cfg["outputs"]["run_dir"], f"{datetime.now():%Y%m%d_%H%M%S}")
ckpt = fit(cfg, X[tr], M[tr], X[va], M[va], run_dir)
print(f"best checkpoint: {ckpt}")
