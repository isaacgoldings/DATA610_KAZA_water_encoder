# KAZA water encoder

Input set 2 of the DATA610 KAZA water comparison: a self-supervised MLP autoencoder that turns
each pixel's 2021 year of monthly Sentinel-2 + Sentinel-1 composites (12 months × 12
channels) into a 24-number embedding, the same size as the two-date input.

Plan and reasoning: [docs/encoder_plan.md](docs/encoder_plan.md).
What is in each output table, for the MLP: [docs/handoff.md](docs/handoff.md).
Status: built and run end to end on the stand-in labels (2026-12-02). First results:
docs/encoder_plan.md section 11.

## Inputs

The point tables from `../DATA610_KAZA_water_dataset_creator` (`data.samples_dir` in
`config/config.yaml`): `points.parquet`, `monthly.parquet`, `twodate.parquet`.

## Run

```bash
conda activate deepssf                     # has torch (MPS); or pip install -r requirements.txt
python scripts/01_make_splits.py           # block-grouped train/val/test, shared with the MLP
python scripts/02_train_encoder.py         # self-supervised, train split only (~1 min)
python scripts/03_export_embeddings.py runs/<run>/best.pt   # -> encoder.parquet
python scripts/04_evaluate_encoder.py runs/<run>/best.pt    # -> eval.md, pca + AlphaEarth-24 baselines
python scripts/05_embed_demo_tile.py runs/<run>/best.pt     # -> demo/encoder.tif for the map
python scripts/06_train_alphaearth_encoder.py               # AlphaEarth 64 -> 24 autoencoder (~1 min)
```

## Outputs (gitignored)

```
data/splits.parquet                                  point_id, block_id, split
data/embeddings/kaza_hydro05_2021/encoder.parquet    point_id, E00 … E23 (+ .json)
data/embeddings/kaza_hydro05_2021/pca.parquet        PCA-24 baseline, same layout
data/embeddings/kaza_hydro05_2021/alphaearth_pca24.parquet   point_id, A00 … A23
data/embeddings/kaza_hydro05_2021/alphaearth_encoder.parquet point_id, A00 … A23 (autoencoder)
data/embeddings/kaza_hydro05_2021/demo/encoder.tif   24 bands on the demo-tile grid
runs/<timestamp>/                                    best.pt, history.csv, summary.json, eval.md
```

## Layout

```
config/config.yaml   all settings
src/config.py        config loading
src/data.py          monthly.parquet -> (N, 12, 12) values + observed mask; normalizer; gap fill (baselines only)
src/splits.py        block-grouped, class-stratified split
src/model.py         MLP Encoder + Decoder
src/train.py         masking, masked loss, training loop
src/embed.py         checkpoint -> embeddings
scripts/01-06        the run steps above
```
