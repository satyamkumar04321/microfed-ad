"""PyTorch autoencoder architectures for MicroFed-AD.

Provides two lightweight sequence autoencoders tailored for edge deployment:
  1. ConvAE: 1D Convolutional Autoencoder (ultra-compact, ESP32-S3 friendly)
  2. LSTMAE: Recurrent LSTM Autoencoder (temporal baseline for comparison)

Both accept inputs of shape (batch, window_size=24, n_features=5) and
output reconstructed sequences of the exact same shape.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvAE(nn.Module):
    """Compact 1D Convolutional Autoencoder for 24-step multivariate time series."""

    def __init__(self, n_features: int = 5, window_size: int = 24) -> None:
        super().__init__()
        self.n_features = n_features
        self.window_size = window_size

        # Encoder: (B, F, 24) -> (B, 16, 12) -> (B, 8, 6)
        self.enc_conv1 = nn.Conv1d(n_features, 16, kernel_size=3, padding=1)
        self.enc_relu1 = nn.ReLU()
        self.enc_pool1 = nn.MaxPool1d(kernel_size=2)

        self.enc_conv2 = nn.Conv1d(16, 8, kernel_size=3, padding=1)
        self.enc_relu2 = nn.ReLU()
        self.enc_pool2 = nn.MaxPool1d(kernel_size=2)

        # Decoder: (B, 8, 6) -> (B, 16, 12) -> (B, F, 24)
        self.dec_up1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec_conv1 = nn.Conv1d(8, 16, kernel_size=3, padding=1)
        self.dec_relu1 = nn.ReLU()

        self.dec_up2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec_conv2 = nn.Conv1d(16, n_features, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) -> (B, F, T)
        z = x.transpose(1, 2)
        z = self.enc_pool1(self.enc_relu1(self.enc_conv1(z)))
        z = self.enc_pool2(self.enc_relu2(self.enc_conv2(z)))
        out = self.dec_relu1(self.dec_conv1(self.dec_up1(z)))
        out = self.dec_conv2(self.dec_up2(out))
        # (B, F, T) -> (B, T, F)
        return out.transpose(1, 2)


class LSTMAE(nn.Module):
    """Lightweight LSTM Autoencoder for 24-step multivariate time series."""

    def __init__(
        self,
        n_features: int = 5,
        window_size: int = 24,
        hidden_dim: int = 24,
        latent_dim: int = 12,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.window_size = window_size
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        self.enc_lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.enc_proj = nn.Linear(hidden_dim, latent_dim)
        self.enc_relu = nn.ReLU()

        self.dec_lstm = nn.LSTM(
            input_size=latent_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.dec_out = nn.Linear(hidden_dim, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        _, (h_n, _) = self.enc_lstm(x)
        latent = self.enc_relu(self.enc_proj(h_n[-1]))  # (B, latent_dim)
        repeated = latent.unsqueeze(1).repeat(1, self.window_size, 1)  # (B, T, latent_dim)
        dec_seq, _ = self.dec_lstm(repeated)
        return self.dec_out(dec_seq)


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(name: str, n_features: int = 5, window_size: int = 24) -> nn.Module:
    """Factory helper to instantiate Conv-AE or LSTM-AE by name."""
    key = name.strip().lower().replace("_", "-")
    if key in {"conv-ae", "convae", "conv"}:
        return ConvAE(n_features=n_features, window_size=window_size)
    if key in {"lstm-ae", "lstmae", "lstm"}:
        return LSTMAE(n_features=n_features, window_size=window_size)
    raise ValueError(f"Unknown model name '{name}'. Expected 'conv-ae' or 'lstm-ae'.")
