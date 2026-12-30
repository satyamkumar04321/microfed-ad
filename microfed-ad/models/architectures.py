"""PyTorch autoencoder architectures for MicroFed-AD (Conv-AE and LSTM-AE)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvAE(nn.Module):
    """Compact 1D Convolutional Autoencoder for (B, window_size=24, n_features)."""

    def __init__(self, window_size: int = 24, n_features: int = 3, c1: int = 32, c2: int = 16, latent_dim: int = 16) -> None:
        super().__init__()
        if window_size % 4 != 0:
            raise ValueError(f"window_size must be divisible by 4, got {window_size}.")
        self.window_size = window_size
        self.n_features = n_features
        self.c1 = c1
        self.c2 = c2
        self.latent_dim = latent_dim
        self.bottleneck_len = window_size // 4
        self.flat_dim = self.bottleneck_len * c2

        self.enc_conv1 = nn.Conv1d(n_features, c1, kernel_size=3, stride=2, padding=0)
        self.enc_conv2 = nn.Conv1d(c1, c2, kernel_size=3, stride=2, padding=0)
        self.enc_fc = nn.Linear(self.flat_dim, latent_dim)
        self.dec_fc = nn.Linear(latent_dim, self.flat_dim)
        self.dec_conv1 = nn.Conv1d(c2, c1, kernel_size=3, stride=1, padding=1)
        self.dec_conv2 = nn.Conv1d(c1, n_features, kernel_size=3, stride=1, padding=1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = F.pad(x.transpose(1, 2), (0, 1))
        h = F.relu(self.enc_conv1(h))
        h = F.pad(h, (0, 1))
        h = F.relu(self.enc_conv2(h))
        h = h.transpose(1, 2).contiguous().view(x.size(0), self.flat_dim)
        return F.relu(self.enc_fc(h))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.dec_fc(z))
        h = h.view(z.size(0), self.bottleneck_len, self.c2).transpose(1, 2).contiguous()
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = F.relu(self.dec_conv1(h))
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        return self.dec_conv2(h).transpose(1, 2).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))

    def config_dict(self) -> dict:
        return {"arch": "conv_ae", "window_size": self.window_size, "n_features": self.n_features,
                "c1": self.c1, "c2": self.c2, "latent_dim": self.latent_dim}


class LSTMAE(nn.Module):
    """2-layer LSTM Sequence-to-Sequence Autoencoder (ESP32-S3 PSRAM target)."""

    def __init__(self, window_size: int = 24, n_features: int = 3, hidden_dim: int = 48, latent_dim: int = 16, num_layers: int = 2) -> None:
        super().__init__()
        self.window_size = window_size
        self.n_features = n_features
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.num_layers = num_layers
        self.enc_lstm = nn.LSTM(n_features, hidden_dim, num_layers=num_layers, batch_first=True)
        self.enc_fc = nn.Linear(hidden_dim, latent_dim)
        self.dec_lstm = nn.LSTM(latent_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.dec_fc = nn.Linear(hidden_dim, n_features)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        enc_out, _ = self.enc_lstm(x)
        return F.relu(self.enc_fc(enc_out[:, -1, :]))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        dec_out, _ = self.dec_lstm(z.unsqueeze(1).repeat(1, self.window_size, 1))
        return self.dec_fc(dec_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))

    def config_dict(self) -> dict:
        return {"arch": "lstm_ae", "window_size": self.window_size, "n_features": self.n_features,
                "hidden_dim": self.hidden_dim, "latent_dim": self.latent_dim, "num_layers": self.num_layers}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
