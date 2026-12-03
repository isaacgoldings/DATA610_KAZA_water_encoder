"""Embed the demo tile's monthly.tif (from the dataset repo's 04_download_demo_tile.py)
into encoder.tif: 24 float32 bands E00..E23 on the same grid, nodata -9999 where a pixel
has no observed value at all. Bands are picked by their descriptions (m01_B2 ...), so the
*_count bands in monthly.tif are ignored.

usage: python scripts/05_embed_demo_tile.py runs/<run>/best.pt
"""
import _bootstrap  # noqa: F401
import os
import sys

import numpy as np
import rasterio
from rasterio.windows import Window

from src.config import load_config
from src.data import month_prefixes
from src.embed import embed_array

ROWS_PER_BLOCK = 128
ckpt = sys.argv[1]
cfg = load_config()
d, k = cfg["data"], cfg["model"]["embed_dim"]
demo_dir = os.path.join(os.path.dirname(os.path.dirname(d["samples_dir"])), "demo",
                        os.path.basename(d["samples_dir"]))
src_path = os.path.join(demo_dir, "monthly.tif")
out_path = os.path.join(cfg["outputs"]["embeddings_dir"], "demo", "encoder.tif")
os.makedirs(os.path.dirname(out_path), exist_ok=True)

names = [f"{m}_{b}" for m in month_prefixes(d["n_months"]) for b in d["bands"]]
T, C = d["n_months"], len(d["bands"])
with rasterio.open(src_path) as src:
    band_idx = [src.descriptions.index(n) + 1 for n in names]
    nodata = src.nodata
    profile = src.profile | {"count": k, "dtype": "float32", "nodata": -9999.0,
                             "compress": "deflate", "tiled": True, "blockxsize": 256, "blockysize": 256}
    with rasterio.open(out_path, "w", **profile) as dst:
        for b in range(k):
            dst.set_band_description(b + 1, f"E{b:02d}")
        for r0 in range(0, src.height, ROWS_PER_BLOCK):
            win = Window(0, r0, src.width, min(ROWS_PER_BLOCK, src.height - r0))
            a = src.read(band_idx, window=win).astype(np.float32)        # (T*C, h, w)
            h, w = a.shape[1:]
            a = a.reshape(T * C, -1).T.reshape(-1, T, C)
            mask = (a != nodata) & np.isfinite(a)
            a = np.where(mask, a, np.nan)
            z = np.full((len(a), k), -9999.0, dtype=np.float32)
            has = mask.any(axis=(1, 2))
            if has.any():
                z[has] = embed_array(ckpt, a[has], mask[has])
            dst.write(z.T.reshape(k, h, w), window=win)
            print(f"rows {r0}-{r0 + h} / {src.height}", end="\r")
print(f"\nwrote {out_path}")
