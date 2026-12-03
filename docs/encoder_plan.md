# KAZA water encoder: plan

Input set 2 of the DATA610 comparison. A small self-supervised encoder compresses each
pixel's full 2021 year of Sentinel-2 reflectance + Sentinel-1 amplitude (12 monthly
composites) into a **24-number embedding**, the same size as the two-date input, so the
team MLP compares like with like:

| # | Input set | Dims | Source |
|---|---|---|---|
| 1 | Two-date S2 + S1 (wet 21 Feb–23 Mar, dry 30 Sep–30 Oct, 30-day windows) | 24 | `twodate.parquet` |
| 2 | **This encoder** over 12 monthly composites | **24** | `encoder.parquet` (this repo) |
| 3 | AlphaEarth annual embedding | 64 | `alphaearth.parquet` |

Status (2026-12-03): **rerun on the final dataset**: 30 m, full KAZA, JRC 2021 labels,
40,000 points (`kaza_full_2021`). Current results are in **section 12**. Sections 3 and 11
describe the earlier 10 m run on the Botswana-only AOI (`kaza_hydro05_2021`) and are kept
for the record.

## 0. Recommendations adopted (note, 2026-12-02)

Isaac asked to adopt the plan's recommendations. What was done with each:

| Recommendation | Status |
|---|---|
| Self-supervised masked autoencoder, labels never used | Done (`src/train.py`) |
| Jan/Feb gaps handled in the model (mask flags, loss on observed only, random month hiding), not imputed | Done |
| One block-grouped, class-stratified split shared with the MLP | Done: `data/splits.parquet`. **Swostika's MLP must read this file.** |
| MLP autoencoder only (no transformer) | Decided by Isaac; done |
| Overfitting safeguards (watch train/val gap; dropout up or hidden 128 if it opens) | Checked: no gap (train 0.049 vs val 0.048 at the best epoch), so hidden 256 / dropout 0.1 kept. Epochs raised 200 → 600 because val loss was still falling; early stopping ends it (epoch 215 on this run). |
| PCA-24 baseline of the monthly values | Done: `pca.parquet` |
| AlphaEarth reduced to 24-d, so dimension isn't the explanation | Done two ways: PCA (`alphaearth_pca24.parquet`) and, added 2026-12-03 at Isaac's request, an autoencoder (`alphaearth_encoder.parquet`, `scripts/06_train_alphaearth_encoder.py`) |
| Encoder evaluation vs. interpolation and month-mean baselines, plus a linear probe | Done: `runs/<run>/eval.md` |
| Demo-tile embedding for the prediction map | Done: `demo/encoder.tif` |
| Cap points per block for year-round water (section 3) | **Not done here**: a change to the dataset repo's sampling. Raise with the team. |
| More unlabeled pixels if the encoder is data-starved | Not needed so far (no overfitting). |

## 1. Recommendations (read this if nothing else)

1. **Self-supervised, no labels.** Train as a masked autoencoder: hide some observed
   months and values, reconstruct the whole year from the 24-d bottleneck. The encoder
   never sees a label, so the MLP comparison measures the representation, not a second
   supervised model. (A supervised encoder would just be a bigger classifier.)
2. **Handle the Jan/Feb gaps inside the model, don't fill them in the data.** The model
   gets every value plus a per-value "observed" flag; the loss only counts observed
   values. Randomly hiding whole months during training teaches it to cope with missing
   months, which is exactly the Jan/Feb situation. Nothing is imputed before the encoder.
   This settles the open "January gap" question in favour of handling it in training code.
3. **One block-grouped split, shared with the MLP.** `data/splits.parquet` (point_id,
   block_id, split) assigns whole 5 km blocks to train / val / test (70/15/15). The
   encoder is fit on train only (val for early stopping), then embeds all points. The MLP
   must use the **same file**; otherwise encoder-train pixels can land in MLP-test.
4. **A plain MLP autoencoder.** Decided 2026-12-02: no transformer. The series is
   always the same 12 calendar months in the same order, which is where a flat MLP does
   well, and it is faster to train and has fewer settings to tune in a one-week project.
5. **Add a PCA-24 baseline** of the 144 monthly values. It costs minutes and answers the
   obvious presentation question: "does the encoder beat plain dimensionality reduction?"

## 2. Data (checked 2026-12-02)

From `../DATA610_KAZA_water_dataset_creator/data/samples/kaza_hydro05_2021/`:

- `points.parquet`: 40,000 points; 30,000 balanced (10k per class) + 10,000 proportional;
  6,087 blocks.
- `twodate.parquet`: **24 feature columns** (`wet_|dry_` × 10 S2 bands + VV + VH) plus
  4 `*_count` columns. This is the target embedding size; `03_export_embeddings.py`
  asserts it.
- `monthly.parquet`: 144 feature columns (`m01_B2 … m12_VH`) + 24 counts →
  array `(40000, 12 months, 12 channels)`. 97.7% of values observed. S2 missing for
  16% of pixels in January and February (3.4% missing both); every other month < 0.5%.
  S1 is complete. No pixel has an entirely empty month (S1 is always there).
- Scales: S2 reflectance 0–0.8, S1 in dB (VV ≈ −15 ± 4, VH ≈ −24 ± 5). Standardize each
  channel with train-split mean/std over observed values (`src/data.py`).
- No coordinates go into the encoder (x, y, lon, lat, block_id stay out), so it cannot
  learn location shortcuts.

## 3. Splits (implemented: `scripts/01_make_splits.py`)

`StratifiedGroupKFold` (20 folds, grouped by `block_id`, stratified by label): 14 folds
train, 3 val, 3 test. For the final 30 m split see section 12; the year-round
clustering below no longer applies there. Result on the earlier 10 m data:

| split | balanced 0 / 1 / 2 | proportional 0 / 1 / 2 | points |
|---|---|---|---|
| train | 7059 / 7012 / 8013 | 6701 / 215 / 15 | 29,015 |
| val | 1485 / 1503 / 992 | 1464 / 45 / 2 | 5,491 |
| test | 1456 / 1485 / 995 | 1493 / 64 / 1 | 5,494 |

**Issue to raise with the team.** Year-round water is concentrated in a few blocks: 258
blocks hold any, and the top 5 hold 40% of year-round points (~800 points each in one
5 km block). Whole blocks can't be split, so a plain random block split put 2,729
year-round points in test and only 5,742 in train; stratifying fixes the ratio but test
year-round accuracy still rests on a handful of water bodies. Options for the dataset
repo: cap points per block per class in balanced sampling, or report per-class results
with that caveat. The proportional sample has only 18 year-round points in total, so it
can't measure year-round accuracy at all. Recheck all of this when the team's labels
replace the JRC stand-in.

## 4. Model

Input per pixel: `x` (12, 12) standardized with 0 at gaps, `mask` (12, 12) observed flags.

**Encoder**: flatten [x·mask, mask] (144 values + 144 flags = 288) → 256 → 256 → 24
= **z**. ReLU, dropout 0.1. The flags let it tell a real 0 from a gap.

**Decoder**: 24 → 256 → 256 → 144, reshaped to (12, 12). Discarded after training.

~250k parameters in all; trains in minutes on the Mac (MPS) with 29k pixels.

z is left unnormalized (the MLP standardizes its inputs anyway).

## 5. Training (`src/train.py`)

- Data: train split, all 29k points (balanced + proportional; labels unused). Val split
  for early stopping only.
- Per batch, the encoder sees a reduced mask: 0–3 whole observed months hidden, then 15%
  of the remaining values hidden. Loss = MSE over **all originally observed** values,
  so hidden ones must be reconstructed; true gaps never enter the loss.
- AdamW, lr 1e-3, weight decay 1e-4, batch 512, up to 600 epochs, early stop after 20
  epochs without val improvement. Val uses a fixed-seed mask so losses are comparable.
- Seeded; `runs/<timestamp>/` gets `best.pt` (weights + normalizer + config),
  `history.csv`.

**Risk: too little data.** 29k pixels is small for ~250k parameters. Watch the gap
between train and val loss; if val loss stalls well above train, first raise dropout or
shrink the hidden layers to 128, then add more unlabeled pixels: ask the
dataset repo for ~100k extra random points **inside train blocks only** (monthly set,
no labels needed).

## 6. Outputs

- `data/embeddings/kaza_hydro05_2021/encoder.parquet`: `point_id, E00 … E23` for all
  40k points, same layout as `alphaearth.parquet`; join on `point_id`. Sidecar `.json`
  with checkpoint hash, config, val loss.
- `pca.parquet` (same layout) from `04_evaluate_encoder.py`.
- `encoder.tif` (24 bands) for the demo tile, from the dataset repo's demo `monthly.tif`
  (`05_embed_demo_tile.py`), for the prediction map.

## 7. Evaluation of the encoder itself (`04_evaluate_encoder.py`)

Before handing embeddings over:
1. Val reconstruction RMSE of hidden values, per band and month, vs. two baselines:
   circular linear interpolation in time, and train-split month means. The encoder should
   beat both, or the embedding is not capturing the pixel's own seasonality.
2. The same restricted to January/February: how well it fills the real gap months.
3. Linear probe (logistic regression train → val) on encoder vs. PCA-24 vs. two-date.
   A sanity check only; the reported comparison is the team MLP on the test split.

## 8. Fairness notes for the write-up

- Encoder and two-date are both 24-d; AlphaEarth is 64-d. Consider also reporting
  AlphaEarth reduced to 24 by PCA (fit on train) so dimension isn't the explanation.
- AlphaEarth was trained on far more data and years; ours sees one year at 29k pixels.
  That's the point of the comparison, but say it.
- The Okavango Delta floods Jun–Aug, which the two-date wet/dry windows miss but the
  monthly series covers. Expect the encoder's gain over two-date to concentrate there;
  worth a per-region breakdown if time allows.

## 9. Schedule (results due 12-06)

| Day | Step | Done when |
|---|---|---|
| 12-02 | Splits, data loading | `splits.parquet` written, class mix printed ✓ |
| 12-02 | MLP autoencoder + training loop + masking | val loss falls and beats both baselines ✓ |
| 12-02 | Export `encoder.parquet`, PCA-24, probe | 40,000 × 24, joins on point_id, no NaN ✓ |
| 12-02 | Demo-tile embedding | `encoder.tif`, 24 bands, same grid/CRS as `monthly.tif` ✓ |
| when labels arrive | Rerun 01–05 on the team's labels | new `eval.md`; hand `encoder.parquet` + `splits.parquet` to the MLP |

## 10. Open questions

1. Does the MLP code already have a split? If so, this repo should read it instead of
   writing its own; the encoder must be fit on that split's train part only.
2. Capping points per block for year-round water (section 3): a dataset-repo change.
3. Environment: the dataset repo's `.venv` has no PyTorch. The `deepssf` conda env has
   torch 2.12 (MPS), pandas, scikit-learn, rasterio (tabulate added 2026-12-02) and runs
   everything here.

## 11. First results (2026-12-02, JRC stand-in labels)

Run `runs/20261202_162147` (~1 min training on MPS, 255k parameters, best epoch 195).

**Reconstruction of hidden val values** (RMSE, standardized units; lower is better):

| | all hidden | Jan+Feb hidden |
|---|---|---|
| encoder | **0.278** | **0.367** |
| circular interpolation | 0.452 | 0.596 |
| train month mean | 1.068 | 1.046 |

The encoder beats interpolation in every band and month, so the 24 numbers carry the
pixel's own seasonal curve. January/February are the hardest months (0.39 / 0.34), as
expected. VV is the hardest band (0.39), likely speckle.

**Linear probe, train → val** (sanity check, not the reported result):

| features | balanced acc | year-round recall |
|---|---|---|
| two-date (24) | 0.933 | 0.899 |
| encoder (24) | 0.930 | 0.892 |
| PCA monthly (24) | 0.935 | 0.899 |
| AlphaEarth (64) | 0.956 | 0.947 |
| AlphaEarth PCA (24) | 0.950 | 0.933 |
| AlphaEarth encoder (24) | 0.947 | 0.922 |

Read with care: with a linear classifier the encoder is level with two-date and PCA,
and AlphaEarth leads by ~2 points even at 24-d. The stand-in labels come from JRC
water history (Landsat), which a single wet/dry pair already separates well, so this
may understate what a full year adds; the team's labels and the MLP may change the
picture. Don't treat these numbers as the result.

**AlphaEarth 64 → 24 autoencoder (2026-12-03).** Same training code as the monthly
encoder (one 64-value vector per pixel, 15% of values hidden, hidden layers 128), run
`runs/alphaearth_20261203_075213`, best epoch 252. It keeps slightly less than PCA:
full-input reconstruction error on val 0.047 vs. 0.030 for PCA-24 (standardized units),
and the linear probe is level (0.947 vs. 0.950). AlphaEarth is already a compact,
well-behaved embedding, so a linear reduction loses little and a nonlinear one gains
nothing. Suggested use: feed the **autoencoder** version to the MLP as the like-for-like
comparison (both 24-d sets made by the same kind of model), and report the PCA version
as a check that the reduction method isn't driving the result.

## 12. Final-dataset results (2026-12-03: 30 m, full KAZA, JRC 2021 labels)

Inputs: `kaza_full_2021`, 40,000 points (19,799 no water / 10,124 ephemeral / 10,077
year-round). January S2 is missing for 14.0% of pixels, February 11.2%, March 1.4%,
other months < 0.5%; S1 complete. All outputs are in `data/embeddings/kaza_full_2021/`.

**Split** (`data/splits.parquet`, 12,896 blocks):

| split | balanced 0 / 1 / 2 | proportional 0 / 1 / 2 | points |
|---|---|---|---|
| train | 7004 / 7001 / 6997 | 6859 / 85 / 57 | 28,003 |
| val | 1522 / 1499 / 1500 | 1447 / 22 / 13 | 6,003 |
| test | 1474 / 1500 / 1503 | 1493 / 17 / 7 | 5,994 |

The year-round clustering problem from section 3 is gone: 463 blocks hold year-round
points and the top 5 hold only 5%, so capping points per block is no longer needed. The
proportional sample still has very few water points (124 ephemeral, 77 year-round), so
use it for no-water accuracy and overall map realism, not per-class water scores.

**Runs.** Monthly encoder `runs/20261203_115558` (best epoch 193, early-stopped at 214;
train 0.038 vs val 0.028, so no overfitting). AlphaEarth encoder
`runs/alphaearth_20261203_115715` (best epoch 386). Demo tile `demo/encoder.tif`:
373 × 373 px, EPSG:4326, same grid as the dataset repo's demo `monthly.tif`.

**Reconstruction of hidden val values** (RMSE, standardized units):

| | all hidden | Jan+Feb hidden |
|---|---|---|
| encoder | **0.211** | **0.291** |
| circular interpolation | 0.335 | 0.468 |
| train month mean | 0.937 | 0.904 |

**Linear probe, train → val** (sanity check; the reported result is the team MLP on test):

| features | balanced acc | recall no water | recall ephemeral | recall year-round |
|---|---|---|---|---|
| two-date (24) | 0.942 | 0.969 | 0.867 | 0.991 |
| **encoder (24)** | **0.959** | 0.967 | **0.925** | 0.985 |
| PCA monthly (24) | 0.956 | 0.966 | 0.916 | 0.987 |
| AlphaEarth (64) | 0.966 | 0.971 | 0.940 | 0.989 |
| AlphaEarth PCA (24) | 0.964 | 0.967 | 0.938 | 0.988 |
| AlphaEarth encoder (24) | 0.958 | 0.962 | 0.925 | 0.988 |

Unlike the 10 m run, the full-year encoder now clearly beats the two-date input, and
almost all of the gain is on **ephemeral water** (recall 0.925 vs 0.867). That is the
class a single wet/dry pair should struggle with, since it depends on when and how long
a pixel is wet. The encoder is only slightly ahead of plain PCA of the same monthly
data, so most of the gain comes from using the whole year rather than from the
autoencoder itself. AlphaEarth is still the strongest, and at 24-d the autoencoder
version lands level with ours (0.958 vs 0.959).

