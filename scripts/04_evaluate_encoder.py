"""Encoder sanity checks before handing embeddings to the MLP.

1. Reconstruction of hidden values on the val split (labels unused), in standardized
   units, against two baselines: train-split month means and per-pixel circular linear
   interpolation in time. Overall, per band, per month, and Jan/Feb.
2. Baselines for the MLP comparison, fit on train, written next to encoder.parquet:
   pca.parquet (PCA-24 of the gap-filled 144 monthly values) and
   alphaearth_pca24.parquet (AlphaEarth reduced to 24 so dimension isn't the difference).
3. Linear probe (logistic regression, train -> val) on every feature set, including
   alphaearth_encoder.parquet if 06_train_alphaearth_encoder.py has been run. A sanity check
   only; the reported comparison is the team MLP on the test split.

usage: python scripts/04_evaluate_encoder.py runs/<run>/best.pt
Writes runs/<run>/eval.md.
"""
import _bootstrap  # noqa: F401
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score
from sklearn.preprocessing import StandardScaler

from src.config import load_config
from src.data import fill_circular, load_monthly, load_points, normalize
from src.embed import load_encoder
from src.model import Decoder
from src.train import _val_masks

ckpt = sys.argv[1]
run_dir = os.path.dirname(os.path.abspath(ckpt))
cfg = load_config()
d, k = cfg["data"], cfg["model"]["embed_dim"]
emb_dir = cfg["outputs"]["embeddings_dir"]
point_id, X, M = load_monthly(d["samples_dir"], d["bands"], d["n_months"])
split = pd.read_parquet(cfg["splits"]["path"]).set_index("point_id").loc[point_id, "split"].to_numpy()
tr, va = split == "train", split == "val"
lines = [f"# Encoder evaluation\n\ncheckpoint: `{ckpt}`\n"]

# ---- 1. Reconstruction ---------------------------------------------------------------
enc, ck, device = load_encoder(ckpt)
dec = Decoder(ck["n_channels"], ck["n_months"], k, ck["cfg"]["model"]["hidden"], 0.0)
dec.load_state_dict(ck["decoder"])
dec.to(device).eval()
Xn = normalize(X, M, ck["mean"], ck["std"])
Mva = torch.as_tensor(M[va], device=device)
Mva_enc = _val_masks(Mva, ck["cfg"]["train"]["masking"], ck["cfg"]["train"]["seed"] + 1)
with torch.no_grad():
    pred = dec(enc(torch.as_tensor(Xn[va], device=device), Mva_enc)).cpu().numpy()
Mva, Mva_enc = Mva.cpu().numpy(), Mva_enc.cpu().numpy()
hidden = Mva & ~Mva_enc

month_mean = np.nanmean(np.where(M[tr], Xn[tr], np.nan), axis=0)          # (T, C)
preds = {"encoder": pred,
         "month mean": np.broadcast_to(month_mean, pred.shape),
         "interpolation": fill_circular(Xn[va], Mva_enc)}
truth = Xn[va]


def rmse(p, sel):
    return float(np.sqrt(((p - truth) ** 2)[sel].mean()))


lines.append("## 1. Reconstruction of hidden val values (RMSE, standardized units)\n")
lines.append(f"{hidden.sum():,} hidden values; about 1.0 = no better than the train channel mean.\n")
jf = np.zeros_like(hidden)
jf[:, :2, :] = True
rows = {name: {"all hidden": rmse(p, hidden), "Jan+Feb hidden": rmse(p, hidden & jf)}
        for name, p in preds.items()}
lines.append(pd.DataFrame(rows).T.round(3).to_markdown() + "\n")

for axis_name, labels, axis in (("band", d["bands"], 2), ("month", [f"m{i + 1:02d}" for i in range(d["n_months"])], 1)):
    tab = {}
    for name, p in preds.items():
        tab[name] = []
        for j in range(len(labels)):
            sel = np.zeros_like(hidden)
            if axis == 2:
                sel[:, :, j] = True
            else:
                sel[:, j, :] = True
            tab[name].append(rmse(p, hidden & sel))
    lines.append(f"\nPer {axis_name}:\n\n" + pd.DataFrame(tab, index=labels).T.round(3).to_markdown() + "\n")

# ---- 2. Baseline embeddings -----------------------------------------------------------
os.makedirs(emb_dir, exist_ok=True)
filled = fill_circular(Xn, M).reshape(len(Xn), -1)
pca = PCA(n_components=k, random_state=0).fit(filled[tr])
cols = [f"E{i:02d}" for i in range(k)]
pca_df = pd.DataFrame(pca.transform(filled), columns=cols)
pca_df.insert(0, "point_id", point_id)
pca_df.to_parquet(os.path.join(emb_dir, "pca.parquet"), index=False)

ae = pd.read_parquet(os.path.join(d["samples_dir"], "alphaearth.parquet")).set_index("point_id").loc[point_id]
ae_pca = PCA(n_components=k, random_state=0).fit(ae.to_numpy()[tr])
ae24 = pd.DataFrame(ae_pca.transform(ae.to_numpy()), columns=[f"A{i:02d}" for i in range(k)])
ae24.insert(0, "point_id", point_id)
ae24.to_parquet(os.path.join(emb_dir, "alphaearth_pca24.parquet"), index=False)
lines.append(f"\n## 2. Baselines written to `{emb_dir}`\n\n"
             f"- pca.parquet: PCA-{k} of gap-filled monthly values, "
             f"{pca.explained_variance_ratio_.sum():.1%} of variance\n"
             f"- alphaearth_pca24.parquet: AlphaEarth 64 -> {k}, "
             f"{ae_pca.explained_variance_ratio_.sum():.1%} of variance\n")

# ---- 3. Linear probe -------------------------------------------------------------------
enc_path = os.path.join(emb_dir, "encoder.parquet")
if not os.path.exists(enc_path):
    sys.exit("run scripts/03_export_embeddings.py first (encoder.parquet missing)")
labels = load_points(d["samples_dir"]).set_index("point_id").loc[point_id, "label"].to_numpy()
twodate = pd.read_parquet(os.path.join(d["samples_dir"], "twodate.parquet")).set_index("point_id").loc[point_id]
twodate = twodate[[c for c in twodate.columns if not c.endswith("_count")]]
sets = {
    "two-date (24)": twodate.to_numpy(),
    f"encoder ({k})": pd.read_parquet(enc_path).set_index("point_id").loc[point_id].to_numpy(),
    f"PCA monthly ({k})": pca_df[cols].to_numpy(),
    "AlphaEarth (64)": ae.to_numpy(),
    f"AlphaEarth PCA ({k})": ae24.drop(columns="point_id").to_numpy(),
}
ae_enc_path = os.path.join(emb_dir, "alphaearth_encoder.parquet")   # from 06_train_alphaearth_encoder.py
if os.path.exists(ae_enc_path):
    sets[f"AlphaEarth encoder ({k})"] = pd.read_parquet(ae_enc_path).set_index("point_id").loc[point_id].to_numpy()
probe = {}
for name, F in sets.items():
    F = F.astype(np.float64)
    med = np.nanmedian(F[tr], axis=0)
    F = np.where(np.isnan(F), med, F)                      # two-date has ~0.1% NaN
    sc = StandardScaler().fit(F[tr])
    clf = LogisticRegression(max_iter=3000).fit(sc.transform(F[tr]), labels[tr])
    p = clf.predict(sc.transform(F[va]))
    rec = recall_score(labels[va], p, average=None)
    probe[name] = {"balanced acc": balanced_accuracy_score(labels[va], p),
                   "macro F1": f1_score(labels[va], p, average="macro"),
                   "recall no water": rec[0], "recall ephemeral": rec[1], "recall year-round": rec[2]}
lines.append("\n## 3. Linear probe (logistic regression, train -> val)\n\n"
             "Sanity check only; the reported comparison is the team MLP on test.\n\n"
             + pd.DataFrame(probe).T.round(3).to_markdown() + "\n")

report = "\n".join(lines)
with open(os.path.join(run_dir, "eval.md"), "w") as fh:
    fh.write(report)
print(report)
