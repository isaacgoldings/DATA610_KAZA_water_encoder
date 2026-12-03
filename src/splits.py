"""One spatial train/val/test split by block_id, shared with the MLP comparison."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

N_FOLDS = 20  # fractions are rounded to multiples of 1/20


def make_block_splits(points: pd.DataFrame, fractions: dict, seed: int) -> pd.DataFrame:
    """Assign whole 5 km blocks to train/val/test, keeping the class mix of each split as
    close to the overall mix as whole blocks allow. Returns point_id, block_id, split."""
    folds = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    fold = np.empty(len(points), dtype=int)
    for k, (_, idx) in enumerate(folds.split(points, points["label"], points["block_id"])):
        fold[idx] = k
    n_train = round(fractions["train"] * N_FOLDS)
    n_val = round(fractions["val"] * N_FOLDS)
    out = points[["point_id", "block_id"]].copy()
    out["split"] = np.where(fold < n_train, "train", np.where(fold < n_train + n_val, "val", "test"))
    return out
