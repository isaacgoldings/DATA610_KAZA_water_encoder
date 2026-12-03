"""Shrink AlphaEarth's 64-d annual embedding to 24-d with an autoencoder, so all three
input sets reach the MLP at the same size. Reuses src/train.py and src/model.py: each
pixel is treated as one "month" of 64 channels with nothing missing.

Trains on the TRAIN split (val for early stopping), labels unused, then embeds all points.

Writes runs/alphaearth_<timestamp>/ and
       data/embeddings/<aoi>_<year>/alphaearth_encoder.parquet  (point_id, A00 ... A23)
"""
import _bootstrap  # noqa: F401
import copy
import os
from datetime import datetime

import numpy as np
import pandas as pd

from src.config import load_config
from src.embed import embed_array
from src.train import fit

cfg = load_config()
k = cfg["model"]["embed_dim"]
ae = pd.read_parquet(os.path.join(cfg["data"]["samples_dir"], "alphaearth.parquet"))
point_id = ae["point_id"].to_numpy()
A = ae.drop(columns="point_id").to_numpy(np.float32)[:, None, :]      # (N, 1, 64)
M = ~np.isnan(A)
assert M.all(), "AlphaEarth has missing values; masking would need a second look"
split = pd.read_parquet(cfg["splits"]["path"]).set_index("point_id").loc[point_id, "split"].to_numpy()
tr, va = split == "train", split == "val"

acfg = copy.deepcopy(cfg)
acfg["model"]["hidden"] = cfg["alphaearth_encoder"]["hidden"]
acfg["train"]["masking"] = {"month_drop_max": 0,
                            "element_mask_frac": cfg["alphaearth_encoder"]["element_mask_frac"]}
run_dir = os.path.join(cfg["outputs"]["run_dir"], f"alphaearth_{datetime.now():%Y%m%d_%H%M%S}")
ckpt = fit(acfg, A[tr], M[tr], A[va], M[va], run_dir)

Z = embed_array(ckpt, A, M)
assert Z.shape == (len(point_id), k) and np.isfinite(Z).all()
out = pd.DataFrame(Z, columns=[f"A{i:02d}" for i in range(k)])
out.insert(0, "point_id", point_id)
path = os.path.join(cfg["outputs"]["embeddings_dir"], "alphaearth_encoder.parquet")
os.makedirs(os.path.dirname(path), exist_ok=True)
out.to_parquet(path, index=False)
print(f"best checkpoint: {ckpt}\nwrote {path}  {out.shape}")
