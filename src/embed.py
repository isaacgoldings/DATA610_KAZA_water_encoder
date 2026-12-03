"""Run a trained encoder over pixels: point tables or the demo-tile raster."""
from __future__ import annotations

import numpy as np
import torch

from src.data import normalize
from src.model import Encoder
from src.train import pick_device


def load_encoder(checkpoint: str, device: torch.device | None = None):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    m = ck["cfg"]["model"]
    enc = Encoder(ck["n_channels"], ck["n_months"], m["embed_dim"], m["hidden"], m["dropout"])
    enc.load_state_dict(ck["encoder"])
    device = device or pick_device(ck["cfg"]["train"]["device"])
    return enc.to(device).eval(), ck, device


def embed_array(checkpoint: str, X: np.ndarray, mask: np.ndarray, batch_size: int = 8192) -> np.ndarray:
    """(N, T, C) raw values + mask -> (N, embed_dim), using the normalizer stored in the
    checkpoint and the full observed mask (no training-time masking)."""
    enc, ck, device = load_encoder(checkpoint)
    Xn = normalize(X, mask, ck["mean"], ck["std"])
    out = []
    with torch.no_grad():
        for i in range(0, len(Xn), batch_size):
            x = torch.as_tensor(Xn[i:i + batch_size], device=device)
            m = torch.as_tensor(mask[i:i + batch_size], device=device)
            out.append(enc(x, m).cpu().numpy())
    return np.concatenate(out).astype(np.float32)
