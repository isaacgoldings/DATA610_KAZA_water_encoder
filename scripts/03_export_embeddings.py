"""Embed ALL points (train/val/test) with a trained checkpoint -> encoder.parquet (+ .json).

Columns: point_id, E00 ... E23, same layout as alphaearth.parquet, so the MLP joins it
on point_id.

usage: python scripts/03_export_embeddings.py runs/<run>/best.pt
"""
import _bootstrap  # noqa: F401
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.data import load_monthly, n_twodate_features
from src.embed import embed_array

ckpt = os.path.abspath(sys.argv[1])
cfg = load_config()
d = cfg["data"]
k = cfg["model"]["embed_dim"]
assert k == n_twodate_features(d["samples_dir"]), "embed_dim must equal the two-date feature count"

point_id, X, M = load_monthly(d["samples_dir"], d["bands"], d["n_months"])
Z = embed_array(ckpt, X, M)
assert Z.shape == (len(point_id), k) and np.isfinite(Z).all()
out = pd.DataFrame(Z, columns=[f"E{i:02d}" for i in range(k)])
out.insert(0, "point_id", point_id)

out_dir = cfg["outputs"]["embeddings_dir"]
os.makedirs(out_dir, exist_ok=True)
path = os.path.join(out_dir, "encoder.parquet")
out.to_parquet(path, index=False)

ck = torch.load(ckpt, map_location="cpu", weights_only=False)
with open(ckpt, "rb") as fh:
    sha = hashlib.sha256(fh.read()).hexdigest()
with open(path.replace(".parquet", ".json"), "w") as fh:
    json.dump(dict(created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   checkpoint=ckpt, checkpoint_sha256=sha, best_epoch=ck["epoch"],
                   val_loss=ck["val_loss"], val_loss_hidden=ck["val_loss_hidden"],
                   splits=cfg["splits"]["path"], samples_dir=d["samples_dir"],
                   bands=d["bands"], model=ck["cfg"]["model"], train=ck["cfg"]["train"]),
              fh, indent=2)
print(f"wrote {path}  {out.shape}")
