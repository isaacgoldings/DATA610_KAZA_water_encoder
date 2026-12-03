"""Write data/splits.parquet: one block-grouped train/val/test split for encoder AND MLP."""
import _bootstrap  # noqa: F401
import os

from src.config import load_config
from src.data import load_points
from src.splits import make_block_splits

cfg = load_config()
points = load_points(cfg["data"]["samples_dir"])
splits = make_block_splits(points, cfg["splits"]["fractions"], cfg["splits"]["seed"])
os.makedirs(os.path.dirname(cfg["splits"]["path"]), exist_ok=True)
splits.to_parquet(cfg["splits"]["path"], index=False)

# Report class mix per split and sample type so a lopsided split is visible.
df = splits.merge(points[["point_id", "label", "sample"]], on="point_id")
print(df.groupby(["split", "sample"])["label"].value_counts().unstack().fillna(0).astype(int))
print(f"wrote {cfg['splits']['path']}")
