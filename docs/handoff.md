# Handoff: what is in each parquet file

For whoever trains the MLP classifier. Each file is one table with one row per sample
point. Every table has a `point_id` column, and you join tables on it.

> **Current as of 2026-12-03.** All outputs here were made from the final dataset tables
> (`kaza_full_2021`: 30 m, full KAZA, JRC 2021 labels, 40,000 points). Monthly encoder run
> `runs/20261203_115558`, AlphaEarth encoder run `runs/alphaearth_20261203_115715`.
> Outputs from the earlier 10 m data are in `data/embeddings/kaza_hydro05_2021/`; don't
> use them (their `point_id`s don't match the new tables).

## Files from this repo

Paths are relative to this repo. `<set>` is the dataset name, e.g. `kaza_full_2021`.

| File | Columns | What it is |
|---|---|---|
| `data/splits.parquet` | `point_id`, `block_id`, `split` | The train / val / test assignment (`split` is one of `train`, `val`, `test`; about 70/15/15). Whole 5 km blocks (`block_id`) go to one split, balanced by class. **The MLP must use this split**: the encoders were fit on `train` only, so using another split would leak their training pixels into your test set. |
| `data/embeddings/<set>/encoder.parquet` | `point_id`, `E00` … `E23` | **Input set 2.** Our MLP autoencoder's 24-number summary of each pixel's 12 monthly S2 + S1 composites. Fit without labels on the train split, then run on every point. No NaN: January/February cloud gaps are handled inside the encoder. |
| `data/embeddings/<set>/encoder.json` | (sidecar) | Which checkpoint made `encoder.parquet` (path + SHA-256), its best epoch and val loss, and the config used. |
| `data/embeddings/<set>/alphaearth_encoder.parquet` | `point_id`, `A00` … `A23` | **AlphaEarth cut to 24 numbers** by the same kind of autoencoder (fit on train, no labels). This is the like-for-like version of input set 3. |
| `data/embeddings/<set>/alphaearth_pca24.parquet` | `point_id`, `A00` … `A23` | AlphaEarth cut to 24 by PCA (fit on train). A check that the reduction method isn't driving the result. |
| `data/embeddings/<set>/pca.parquet` | `point_id`, `E00` … `E23` | PCA-24 of the 144 monthly values (gaps filled by interpolation, PCA fit on train). A check on whether the encoder beats plain dimension reduction. |

Also in `data/embeddings/<set>/demo/encoder.tif`: the encoder run over the demo tile
(24 bands, `E00` … `E23`, same grid as the dataset repo's demo `monthly.tif`), for the
prediction map.

**Watch the column names when you combine tables.** `encoder.parquet` and `pca.parquet`
both use `E00` … `E23`. `alphaearth_encoder.parquet`, `alphaearth_pca24.parquet` and the
raw `alphaearth.parquet` all use `A00` …. Train on one feature set at a time, or add a
prefix before merging two.

Embedding values are unscaled floats (roughly −12 to +11 for `encoder.parquet`).
Standardize them with train-split mean/std before the MLP, as for the other sets.

## Files from the dataset repo (inputs)

These are in `../DATA610_KAZA_water_dataset_creator/data/samples/<set>/`; its README
is the authority. The short version:

| File | Columns | Use |
|---|---|---|
| `points.parquet` | `point_id`, `sample`, `row`, `col`, `label`, `label_reclass`, `x`, `y`, `lon`, `lat`, `block_id` | Ground truth is **`label`** = the JRC 2021 yearly class: 0 = no water, 1 = ephemeral, 2 = year-round. `label_reclass` is the older multi-year reclass, kept for reference only. `sample` is `balanced` (10,000 per class) or `proportional` (natural class mix). Don't feed coordinates, `block_id` or `label_reclass` to the MLP. |
| `twodate.parquet` | `point_id`, `wet_B2` … `wet_VH`, `dry_B2` … `dry_VH`, 4 `*_count` | **Input set 1.** 24 features: 10 S2 bands + VV + VH for a wet and a dry 30-day window. The `*_count` columns are data-quality counts, not features. A few NaN where the dry window had no clear view. |
| `monthly.parquet` | `point_id`, `m01_B2` … `m12_VH`, 24 `*_count` | The encoder's input (144 values); the MLP doesn't use it directly. January/February cloud gaps are NaN. |
| `alphaearth.parquet` | `point_id`, `A00` … `A63` | **Input set 3**, full 64-d AlphaEarth. |

All four tables have exactly **40,000 rows** with the same `point_id`s (final as of
2026-12-03). Class counts: 19,799 no water, 10,124 ephemeral, 10,077 year-round
(balanced 10,000 each; proportional 9,799 / 124 / 77).

**`point_id` is not contiguous** (some original points were swapped for an ephemeral
top-up with ids 40000 and up), so always join on `point_id`, never by row position or
index. The pre-trim 44,218-row versions are backed up in the dataset repo's
`data/samples/kaza_full_2021/pre_trim_44k/`; don't use them.

## Putting it together

```python
import pandas as pd

S = "../DATA610_KAZA_water_dataset_creator/data/samples/kaza_full_2021/"
E = "data/embeddings/kaza_full_2021/"

pts = pd.read_parquet(S + "points.parquet")[["point_id", "label", "sample"]]
splits = pd.read_parquet("data/splits.parquet")[["point_id", "split"]]

feature_sets = {
    "twodate":    pd.read_parquet(S + "twodate.parquet").filter(regex="^point_id$|^(wet|dry)_(?!.*count)"),
    "encoder":    pd.read_parquet(E + "encoder.parquet"),
    "alphaearth": pd.read_parquet(E + "alphaearth_encoder.parquet"),   # or S + "alphaearth.parquet" for 64-d
}

for name, F in feature_sets.items():
    df = pts.merge(splits, on="point_id").merge(F, on="point_id")
    X_cols = [c for c in F.columns if c != "point_id"]
    train, val, test = (df[df.split == s] for s in ("train", "val", "test"))
    # standardize X with train mean/std, fit on train, tune on val, report on test once
```

Report results per class as well as overall. The `proportional` points have very few
water pixels (124 ephemeral, 77 year-round), so per-class water scores should come from
the `balanced` test points. Current split and encoder results: `docs/encoder_plan.md`,
section 12.
