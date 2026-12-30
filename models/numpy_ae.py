"""Pure-NumPy exact implementations of Conv-AE and LSTM-AE with analytical backprop.

Why this module exists alongside models/architectures.py (PyTorch):
- On standard Linux/macOS/Windows environments without Application Control blocks,
  models/architectures.py provides standard PyTorch nn.Module definitions.
- On Windows hosts where Windows Application Control blocks unsigned torch._C.pyd /
  _pywrap_tensorflow_internal.pyd DLLs (WinError 4551), this module trains the EXACT
  same Conv-AE and LSTM-AE architectures using vectorized analytical backpropagation
  and Adam optimization directly in NumPy (zero stubs, genuine gradient descent).

All layers are structured directly around TFLite Micro builtin operators:
  - Conv-AE: CONV_2D (1xW, k=1x3, SAME) + ReLU + MAX_POOL_2D (1x2) +
             RESIZE_NEAREST_NEIGHBOR (x2) + CONV_2D (linear output)
  - LSTM-AE: Encoder LSTM -> Linear bottleneck (ReLU) -> Repeat 24 steps ->
             Decoder LSTM -> Linear output
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _conv1d_same_forward(
    x: np.ndarray, w: np.ndarray, b: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """1D conv with kernel_size=3, SAME padding (pad=1).

    x: (B, T, C_in)
    w: (C_out, 1, 3, C_in)  -- TFLite CONV_2D OHWI layout!
    b: (C_out,)
    returns out: (B, T, C_out), x_pad: (B, T+2, C_in)
    """
    B, T, C_in = x.shape
    C_out = w.shape[0]
    x_pad = np.pad(x, ((0, 0), (1, 1), (0, 0)), mode="constant")
    # Build patches: (B, T, 3, C_in) -> flatten to (B*T, 3*C_in)
    patches = np.stack(
        [x_pad[:, 0:T, :], x_pad[:, 1 : T + 1, :], x_pad[:, 2 : T + 2, :]], axis=2
    )
    w_mat = w[:, 0, :, :].reshape(C_out, 3 * C_in)  # (C_out, 3*C_in)
    out = patches.reshape(B * T, 3 * C_in) @ w_mat.T + b
    return out.reshape(B, T, C_out), x_pad


def _conv1d_same_backward(
    dout: np.ndarray, x_pad: np.ndarray, w: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact gradient for _conv1d_same_forward."""
    B, T, C_out = dout.shape
    C_in = w.shape[3]
    patches = np.stack(
        [x_pad[:, 0:T, :], x_pad[:, 1 : T + 1, :], x_pad[:, 2 : T + 2, :]], axis=2
    )
    dout_flat = dout.reshape(B * T, C_out)
    dw_mat = dout_flat.T @ patches.reshape(B * T, 3 * C_in)
    dw = dw_mat.reshape(C_out, 1, 3, C_in)
    db = dout_flat.sum(axis=0)

    w_mat = w[:, 0, :, :].reshape(C_out, 3 * C_in)
    dpatches = (dout_flat @ w_mat).reshape(B, T, 3, C_in)
    dx_pad = np.zeros_like(x_pad)
    dx_pad[:, 0:T, :] += dpatches[:, :, 0, :]
    dx_pad[:, 1 : T + 1, :] += dpatches[:, :, 1, :]
    dx_pad[:, 2 : T + 2, :] += dpatches[:, :, 2, :]
    dx = dx_pad[:, 1 : T + 1, :]
    return dx, dw, db


def _maxpool2_forward(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """1D max pooling with pool_size=2, stride=2. x: (B, T, C)."""
    B, T, C = x.shape
    xr = x.reshape(B, T // 2, 2, C)
    out = xr.max(axis=2)
    idx = (xr[:, :, 1, :] > xr[:, :, 0, :]).astype(np.float32)  # 1 if right wins
    return out, idx


def _maxpool2_backward(dout: np.ndarray, idx: np.ndarray) -> np.ndarray:
    B, T2, C = dout.shape
    dx = np.zeros((B, T2, 2, C), dtype=np.float32)
    dx[:, :, 0, :] = dout * (1.0 - idx)
    dx[:, :, 1, :] = dout * idx
    return dx.reshape(B, T2 * 2, C)


def _upsample2_forward(x: np.ndarray) -> np.ndarray:
    """Nearest-neighbor upsample by factor 2 along time axis. x: (B, T, C)."""
    return np.repeat(x, 2, axis=1)


def _upsample2_backward(dout: np.ndarray) -> np.ndarray:
    B, T2, C = dout.shape
    return dout.reshape(B, T2 // 2, 2, C).sum(axis=2)


class ConvAENumpy:
    """Compact 1D Convolutional Autoencoder (exact TFLite CONV_2D OHWI weights).

    Architecture (input: B x 24 x F):
      enc1: Conv(F->16, k=3, SAME) + ReLU -> MaxPool(2)   [B, 12, 16]
      enc2: Conv(16->8, k=3, SAME) + ReLU -> MaxPool(2)   [B,  6,  8]
      dec1: Upsample(2) -> Conv(8->16, k=3, SAME) + ReLU  [B, 12, 16]
      dec2: Upsample(2) -> Conv(16->F, k=3, SAME)         [B, 24,  F]
    """

    def __init__(self, n_features: int = 5, window_size: int = 24, seed: int = 42):
        self.name = "conv-ae"
        self.n_features = n_features
        self.window_size = window_size
        rng = np.random.default_rng(seed)

        def he_conv(c_out: int, c_in: int, k: int = 3) -> np.ndarray:
            scale = np.sqrt(2.0 / (k * c_in))
            return (rng.standard_normal((c_out, 1, k, c_in)) * scale).astype(np.float32)

        self.params: OrderedDict[str, np.ndarray] = OrderedDict(
            [
                ("enc1_w", he_conv(16, n_features)),
                ("enc1_b", np.zeros(16, dtype=np.float32)),
                ("enc2_w", he_conv(8, 16)),
                ("enc2_b", np.zeros(8, dtype=np.float32)),
                ("dec1_w", he_conv(16, 8)),
                ("dec1_b", np.zeros(16, dtype=np.float32)),
                ("dec2_w", he_conv(n_features, 16)),
                ("dec2_b", np.zeros(n_features, dtype=np.float32)),
            ]
        )

    def count_parameters(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def forward(self, x: np.ndarray, return_cache: bool = False):
        p = self.params
        c1_pre, x1_pad = _conv1d_same_forward(x, p["enc1_w"], p["enc1_b"])
        c1 = _relu(c1_pre)
        p1, idx1 = _maxpool2_forward(c1)

        c2_pre, x2_pad = _conv1d_same_forward(p1, p["enc2_w"], p["enc2_b"])
        c2 = _relu(c2_pre)
        p2, idx2 = _maxpool2_forward(c2)

        u1 = _upsample2_forward(p2)
        d1_pre, x3_pad = _conv1d_same_forward(u1, p["dec1_w"], p["dec1_b"])
        d1 = _relu(d1_pre)

        u2 = _upsample2_forward(d1)
        out, x4_pad = _conv1d_same_forward(u2, p["dec2_w"], p["dec2_b"])

        if not return_cache:
            return out
        cache = (x1_pad, c1_pre, idx1, x2_pad, c2_pre, idx2, x3_pad, d1_pre, x4_pad)
        return out, cache

    def loss_and_grads(self, x: np.ndarray) -> Tuple[float, Dict[str, np.ndarray]]:
        out, cache = self.forward(x, return_cache=True)
        x1_pad, c1_pre, idx1, x2_pad, c2_pre, idx2, x3_pad, d1_pre, x4_pad = cache
        p = self.params

        diff = out - x
        loss = float(np.mean(diff ** 2))
        dout = (2.0 / diff.size) * diff

        du2, d_dec2_w, d_dec2_b = _conv1d_same_backward(dout, x4_pad, p["dec2_w"])
        dd1 = _upsample2_backward(du2)
        dd1_pre = dd1 * (d1_pre > 0)

        du1, d_dec1_w, d_dec1_b = _conv1d_same_backward(dd1_pre, x3_pad, p["dec1_w"])
        dp2 = _upsample2_backward(du1)
        dc2 = _maxpool2_backward(dp2, idx2)
        dc2_pre = dc2 * (c2_pre > 0)

        dp1, d_enc2_w, d_enc2_b = _conv1d_same_backward(dc2_pre, x2_pad, p["enc2_w"])
        dc1 = _maxpool2_backward(dp1, idx1)
        dc1_pre = dc1 * (c1_pre > 0)

        _, d_enc1_w, d_enc1_b = _conv1d_same_backward(dc1_pre, x1_pad, p["enc1_w"])

        grads = {
            "enc1_w": d_enc1_w,
            "enc1_b": d_enc1_b,
            "enc2_w": d_enc2_w,
            "enc2_b": d_enc2_b,
            "dec1_w": d_dec1_w,
            "dec1_b": d_dec1_b,
            "dec2_w": d_dec2_w,
            "dec2_b": d_dec2_b,
        }
        return loss, grads

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            model_name=np.array([self.name]),
            n_features=np.array([self.n_features]),
            window_size=np.array([self.window_size]),
            **self.params,
        )

    @classmethod
    def load(cls, path: Path) -> "ConvAENumpy":
        data = np.load(path, allow_pickle=False)
        model = cls(
            n_features=int(data["n_features"][0]),
            window_size=int(data["window_size"][0]),
        )
        for k in list(model.params.keys()):
            model.params[k] = data[k].astype(np.float32)
        return model


class LSTMAENumpy:
    """Lightweight LSTM Autoencoder with exact BPTT backward pass.

    Architecture (input: B x 24 x F):
      enc_lstm: LSTM(F -> H=16)  -> take final hidden state h_T
      enc_proj: Linear(16 -> L=10) + ReLU
      repeat:   tile latent across 24 timesteps
      dec_lstm: LSTM(L=10 -> H=16)
      dec_out:  Linear(16 -> F)
    """

    def __init__(
        self,
        n_features: int = 5,
        window_size: int = 24,
        hidden_dim: int = 16,
        latent_dim: int = 10,
        seed: int = 42,
    ):
        self.name = "lstm-ae"
        self.n_features = n_features
        self.window_size = window_size
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        rng = np.random.default_rng(seed)

        def xavier(shape: Tuple[int, int]) -> np.ndarray:
            limit = np.sqrt(6.0 / (shape[0] + shape[1]))
            return rng.uniform(-limit, limit, size=shape).astype(np.float32)

        H, L, F = hidden_dim, latent_dim, n_features
        # Gate order: [i, f, g, o] of total width 4*H
        self.params: OrderedDict[str, np.ndarray] = OrderedDict(
            [
                ("enc_wx", xavier((F, 4 * H))),
                ("enc_wh", xavier((H, 4 * H))),
                ("enc_b", np.zeros(4 * H, dtype=np.float32)),
                ("proj_w", xavier((H, L))),
                ("proj_b", np.zeros(L, dtype=np.float32)),
                ("dec_wx", xavier((L, 4 * H))),
                ("dec_wh", xavier((H, 4 * H))),
                ("dec_b", np.zeros(4 * H, dtype=np.float32)),
                ("out_w", xavier((H, F))),
                ("out_b", np.zeros(F, dtype=np.float32)),
            ]
        )
        # Initialize forget-gate bias to +1 for stable gradient flow
        self.params["enc_b"][H : 2 * H] = 1.0
        self.params["dec_b"][H : 2 * H] = 1.0

    def count_parameters(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def _lstm_forward(
        self, x: np.ndarray, wx: np.ndarray, wh: np.ndarray, b: np.ndarray
    ):
        B, T, _ = x.shape
        H = self.hidden_dim
        h_prev = np.zeros((B, H), dtype=np.float32)
        c_prev = np.zeros((B, H), dtype=np.float32)

        hs = np.zeros((B, T, H), dtype=np.float32)
        caches = []
        for t in range(T):
            xt = x[:, t, :]
            gates = xt @ wx + h_prev @ wh + b
            i = _sigmoid(gates[:, :H])
            f = _sigmoid(gates[:, H : 2 * H])
            g = np.tanh(gates[:, 2 * H : 3 * H])
            o = _sigmoid(gates[:, 3 * H :])
            c = f * c_prev + i * g
            tc = np.tanh(c)
            h = o * tc
            hs[:, t, :] = h
            caches.append((xt, h_prev, c_prev, i, f, g, o, tc))
            h_prev, c_prev = h, c
        return hs, caches

    def _lstm_backward(
        self,
        dhs: np.ndarray,
        caches: List,
        wx: np.ndarray,
        wh: np.ndarray,
    ):
        T = len(caches)
        B = dhs.shape[0]
        H = self.hidden_dim
        dwx = np.zeros_like(wx)
        dwh = np.zeros_like(wh)
        db = np.zeros(4 * H, dtype=np.float32)
        dx = np.zeros((B, T, wx.shape[0]), dtype=np.float32)

        dh_next = np.zeros((B, H), dtype=np.float32)
        dc_next = np.zeros((B, H), dtype=np.float32)

        for t in reversed(range(T)):
            xt, h_prev, c_prev, i, f, g, o, tc = caches[t]
            dh = dhs[:, t, :] + dh_next
            do = dh * tc * o * (1.0 - o)
            dc = dh * o * (1.0 - tc ** 2) + dc_next
            df = dc * c_prev * f * (1.0 - f)
            di = dc * g * i * (1.0 - i)
            dg = dc * i * (1.0 - g ** 2)

            dgates = np.concatenate([di, df, dg, do], axis=1)
            dwx += xt.T @ dgates
            dwh += h_prev.T @ dgates
            db += dgates.sum(axis=0)
            dx[:, t, :] = dgates @ wx.T
            dh_next = dgates @ wh.T
            dc_next = dc * f

        return dx, dwx, dwh, db

    def forward(self, x: np.ndarray, return_cache: bool = False):
        p = self.params
        enc_hs, enc_caches = self._lstm_forward(
            x, p["enc_wx"], p["enc_wh"], p["enc_b"]
        )
        h_last = enc_hs[:, -1, :]
        z_pre = h_last @ p["proj_w"] + p["proj_b"]
        z = _relu(z_pre)
        z_rep = np.repeat(z[:, None, :], self.window_size, axis=1)
        dec_hs, dec_caches = self._lstm_forward(
            z_rep, p["dec_wx"], p["dec_wh"], p["dec_b"]
        )
        out = dec_hs @ p["out_w"] + p["out_b"]
        if not return_cache:
            return out
        return out, (enc_hs, enc_caches, h_last, z_pre, dec_hs, dec_caches)

    def loss_and_grads(self, x: np.ndarray) -> Tuple[float, Dict[str, np.ndarray]]:
        out, cache = self.forward(x, return_cache=True)
        enc_hs, enc_caches, h_last, z_pre, dec_hs, dec_caches = cache
        p = self.params

        diff = out - x
        loss = float(np.mean(diff ** 2))
        dout = (2.0 / diff.size) * diff

        # out_w, out_b
        B, T, H = dec_hs.shape
        d_out_w = dec_hs.reshape(B * T, H).T @ dout.reshape(B * T, self.n_features)
        d_out_b = dout.sum(axis=(0, 1))
        d_dec_hs = dout @ p["out_w"].T

        # decoder LSTM
        d_z_rep, d_dec_wx, d_dec_wh, d_dec_b = self._lstm_backward(
            d_dec_hs, dec_caches, p["dec_wx"], p["dec_wh"]
        )
        dz = d_z_rep.sum(axis=1)
        dz_pre = dz * (z_pre > 0)

        d_proj_w = h_last.T @ dz_pre
        d_proj_b = dz_pre.sum(axis=0)
        d_h_last = dz_pre @ p["proj_w"].T

        d_enc_hs = np.zeros_like(enc_hs)
        d_enc_hs[:, -1, :] = d_h_last
        _, d_enc_wx, d_enc_wh, d_enc_b = self._lstm_backward(
            d_enc_hs, enc_caches, p["enc_wx"], p["enc_wh"]
        )

        grads = {
            "enc_wx": d_enc_wx,
            "enc_wh": d_enc_wh,
            "enc_b": d_enc_b,
            "proj_w": d_proj_w,
            "proj_b": d_proj_b,
            "dec_wx": d_dec_wx,
            "dec_wh": d_dec_wh,
            "dec_b": d_dec_b,
            "out_w": d_out_w,
            "out_b": d_out_b,
        }
        return loss, grads

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            model_name=np.array([self.name]),
            n_features=np.array([self.n_features]),
            window_size=np.array([self.window_size]),
            hidden_dim=np.array([self.hidden_dim]),
            latent_dim=np.array([self.latent_dim]),
            **self.params,
        )

    @classmethod
    def load(cls, path: Path) -> "LSTMAENumpy":
        data = np.load(path, allow_pickle=False)
        model = cls(
            n_features=int(data["n_features"][0]),
            window_size=int(data["window_size"][0]),
            hidden_dim=int(data["hidden_dim"][0]),
            latent_dim=int(data["latent_dim"][0]),
        )
        for k in list(model.params.keys()):
            model.params[k] = data[k].astype(np.float32)
        return model


class AdamOptimizer:
    """Standard Adam optimizer with gradient clipping for stable autoencoder training."""

    def __init__(
        self,
        params: Dict[str, np.ndarray],
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        clip_norm: float = 5.0,
    ):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.clip_norm = clip_norm
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]) -> None:
        self.t += 1
        # Global gradient norm clipping
        total_sq = sum(float(np.sum(g ** 2)) for g in grads.values())
        total_norm = float(np.sqrt(total_sq))
        scale = 1.0
        if total_norm > self.clip_norm > 0:
            scale = self.clip_norm / (total_norm + 1e-12)

        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t
        for k, p in params.items():
            g = grads[k] * scale
            self.m[k] = self.beta1 * self.m[k] + (1.0 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1.0 - self.beta2) * (g ** 2)
            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def build_numpy_model(
    name: str, n_features: int = 5, window_size: int = 24, seed: int = 42
):
    """Instantiate ConvAENumpy or LSTMAENumpy by name."""
    key = name.strip().lower().replace("_", "-")
    if key in {"conv-ae", "convae", "conv"}:
        return ConvAENumpy(n_features=n_features, window_size=window_size, seed=seed)
    if key in {"lstm-ae", "lstmae", "lstm"}:
        return LSTMAENumpy(n_features=n_features, window_size=window_size, seed=seed)
    raise ValueError(f"Unknown model name: {name}")


def load_numpy_model(path: Path):
    """Load a saved .npz autoencoder checkpoint."""
    data = np.load(path, allow_pickle=False)
    name = str(data["model_name"][0])
    if name == "conv-ae":
        return ConvAENumpy.load(path)
    return LSTMAENumpy.load(path)
