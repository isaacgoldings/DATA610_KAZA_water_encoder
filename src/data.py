"""Read monthly.parquet into a (pixels, months, channels) array plus an observed mask.

Missing values (mostly Jan/Feb Sentinel-2 cloud gaps) are NOT filled here. They stay
visible to the model as mask == False; see docs/encoder_plan.md, "Gaps".
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd


def month_prefixes(n_months: int) -> list[str]:
    return [f"m{m:02d}" for m in range(1, n_months + 1)]


def load_monthly(samples_dir: str, bands: list[str], n_months: int):
    """Return ``point_id`` (N,), ``X`` float32 (N, T, C) with NaN gaps, ``mask`` bool (N, T, C)."""
    df = pd.read_parquet(os.path.join(samples_dir, "monthly.parquet"))
    cols = [f"{m}_{b}" for m in month_prefixes(n_months) for b in bands]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"monthly.parquet lacks {len(missing)} columns, e.g. {missing[:3]}")
    X = df[cols].to_numpy(np.float32).reshape(len(df), n_months, len(bands))
    return df["point_id"].to_numpy(), X, ~np.isnan(X)


def load_points(samples_dir: str) -> pd.DataFrame:
    return pd.read_parquet(os.path.join(samples_dir, "points.parquet"))


def n_twodate_features(samples_dir: str) -> int:
    """Feature count of the two-date set (excluding *_count), the target embedding size."""
    cols = pd.read_parquet(os.path.join(samples_dir, "twodate.parquet")).columns
    return sum(c != "point_id" and not c.endswith("_count") for c in cols)


def fit_normalizer(X: np.ndarray, mask: np.ndarray):
    """Per-channel mean/std over observed values only. Fit on the TRAIN split only."""
    mean = np.nanmean(np.where(mask, X, np.nan), axis=(0, 1))
    std = np.nanstd(np.where(mask, X, np.nan), axis=(0, 1))
    return mean.astype(np.float32), np.maximum(std, 1e-6).astype(np.float32)


def normalize(X: np.ndarray, mask: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Standardize, then put 0 where unobserved (the model reads the mask, not the 0)."""
    return np.where(mask, (X - mean) / std, 0.0).astype(np.float32)


def fill_circular(Xn: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fill unobserved entries of standardized (N, T, C) data by linear interpolation in
    time, wrapping Dec -> Jan. A series with nothing observed gets 0 (the channel mean).
    Used for the PCA baseline and as a reconstruction baseline; NOT fed to the encoder."""
    out = np.where(mask, Xn, 0.0).astype(np.float32)
    n, t, c = Xn.shape
    months = np.arange(t)
    rows, chans = np.nonzero((~mask).any(axis=1) & mask.any(axis=1))
    for i, j in zip(rows, chans):
        obs = mask[i, :, j]
        tt = months[obs]
        out[i, ~obs, j] = np.interp(months[~obs], tt, Xn[i, obs, j], period=t)
    return out
