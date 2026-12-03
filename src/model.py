"""MLP autoencoder: (N, T, C) values + mask -> (N, embed_dim) and back to (N, T, C)."""
from __future__ import annotations

import torch
from torch import nn


def _mlp(n_in: int, hidden: int, n_out: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(hidden, n_out),
    )


class Encoder(nn.Module):
    """Flatten [x * mask, mask] (2*T*C) -> hidden -> hidden -> embed_dim.

    The mask flags let the network tell a real standardized 0 from a gap."""

    def __init__(self, n_channels: int, n_months: int, embed_dim: int, hidden: int, dropout: float):
        super().__init__()
        self.net = _mlp(2 * n_months * n_channels, hidden, embed_dim, dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.float()
        return self.net(torch.cat([x * m, m], dim=-1).flatten(1))


class Decoder(nn.Module):
    """embed_dim -> hidden -> hidden -> T*C, reshaped to (N, T, C). Discarded after training."""

    def __init__(self, n_channels: int, n_months: int, embed_dim: int, hidden: int, dropout: float):
        super().__init__()
        self.shape = (n_months, n_channels)
        self.net = _mlp(embed_dim, hidden, n_months * n_channels, dropout)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).view(-1, *self.shape)


def build(cfg: dict, n_channels: int, n_months: int) -> tuple[Encoder, Decoder]:
    m = cfg["model"]
    args = (n_channels, n_months, m["embed_dim"], m["hidden"], m["dropout"])
    return Encoder(*args), Decoder(*args)
