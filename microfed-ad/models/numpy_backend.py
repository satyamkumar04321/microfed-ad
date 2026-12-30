"""Pure-NumPy training backend for MicroFed-AD (Conv-AE and LSTM-AE).

Mirrors `models/architectures.py` parameter-for-parameter (identical shapes,
keys, TF-'SAME' asymmetric padding, and channels-last flattening) so weights
are interchangeable with PyTorch checkpoints and TFLite FlatBuffer compilers.

Activated automatically when native `torch` DLLs cannot load (e.g., Windows
Application Control WinError 4551), or when explicitly selected via CLI flag.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

StateDict = Dict[str, np.ndarray]


# ---------------------------------------------------------------------------
# Basic differentiable ops (NumPy, float32)
# ---------------------------------------------------------------------------

def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_c))


def _conv1d_fwd(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray,
    stride: int,
    pad_left: int,
    pad_right: int,
) -> Tuple[np.ndarray, Tuple]:
    """x: (B, C_in, T), w: (C_out, C_in, K), b: (C_out,) -> (B, C_out, T_out)."""
    bsz, c_in, t_in = x.shape
    c_out, _, k = w.shape
    x_pad = np.pad(x, ((0, 0), (0, 0), (pad_left, pad_right)), mode="constant")
    t_pad = x_pad.shape[2]
    t_out = (t_pad - k) // stride + 1

    # im2col: (B, T_out, C_in * K)
    cols = np.empty((bsz, t_out, c_in * k), dtype=np.float32)
    for o in range(t_out):
        s = o * stride
        cols[:, o, :] = x_pad[:, :, s : s + k].reshape(bsz, c_in * k)
    w_mat = w.reshape(c_out, c_in * k).T  # (C_in * K, C_out)
    out = np.matmul(cols, w_mat) + b[None, None, :]  # (B, T_out, C_out)
    out = np.transpose(out, (0, 2, 1))               # (B, C_out, T_out)
    cache = (x.shape, x_pad.shape, cols, w, stride, pad_left, pad_right, t_out)
    return out, cache


def _conv1d_bwd(dout: np.ndarray, cache: Tuple) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_shape, x_pad_shape, cols, w, stride, pad_left, pad_right, t_out = cache
    bsz, c_in, t_in = x_shape
    c_out, _, k = w.shape

    dout_t = np.transpose(dout, (0, 2, 1))  # (B, T_out, C_out)
    db = np.sum(dout_t, axis=(0, 1))
    dw_mat = np.einsum("bto,bti->oi", dout_t, cols)
    dw = dw_mat.reshape(c_out, c_in, k)

    w_mat = w.reshape(c_out, c_in * k)
    dcols = np.matmul(dout_t, w_mat)  # (B, T_out, C_in * K)
    dx_pad = np.zeros(x_pad_shape, dtype=np.float32)
    for o in range(t_out):
        s = o * stride
        dx_pad[:, :, s : s + k] += dcols[:, o, :].reshape(bsz, c_in, k)
    end = x_pad_shape[2] - pad_right if pad_right > 0 else x_pad_shape[2]
    dx = dx_pad[:, :, pad_left:end]
    return dx, dw, db


def _upsample2_fwd(x: np.ndarray) -> np.ndarray:
    """Nearest-neighbor 2x upsample along time axis: (B, C, T) -> (B, C, 2T)."""
    return np.repeat(x, repeats=2, axis=2)


def _upsample2_bwd(dout: np.ndarray) -> np.ndarray:
    bsz, ch, t2 = dout.shape
    return dout.reshape(bsz, ch, t2 // 2, 2).sum(axis=3)


def _xavier_conv(rng: np.random.Generator, c_out: int, c_in: int, k: int) -> np.ndarray:
    limit = np.sqrt(6.0 / (c_in * k + c_out * k))
    return rng.uniform(-limit, limit, size=(c_out, c_in, k)).astype(np.float32)


def _xavier_lin(rng: np.random.Generator, out_dim: int, in_dim: int) -> np.ndarray:
    limit = np.sqrt(6.0 / (in_dim + out_dim))
    return rng.uniform(-limit, limit, size=(out_dim, in_dim)).astype(np.float32)


def _ortho_or_xavier(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    limit = np.sqrt(6.0 / (rows + cols))
    return rng.uniform(-limit, limit, size=(rows, cols)).astype(np.float32)


# ---------------------------------------------------------------------------
# Conv-AE (exact mirror of PyTorch models/architectures.py:ConvAE)
# ---------------------------------------------------------------------------

class NumpyConvAE:
    """1D Convolutional Autoencoder with exact forward & analytical backward pass."""

    def __init__(
        self,
        window_size: int = 24,
        n_features: int = 3,
        c1: int = 32,
        c2: int = 16,
        latent_dim: int = 16,
        seed: int = 42,
    ) -> None:
        self.window_size = int(window_size)
        self.n_features = int(n_features)
        self.c1 = int(c1)
        self.c2 = int(c2)
        self.latent_dim = int(latent_dim)
        self.bottleneck_len = self.window_size // 4
        self.flat_dim = self.bottleneck_len * self.c2

        rng = np.random.default_rng(seed)
        self.params: StateDict = OrderedDict([
            ("enc_conv1.weight", _xavier_conv(rng, c1, n_features, 3)),
            ("enc_conv1.bias", np.zeros(c1, dtype=np.float32)),
            ("enc_conv2.weight", _xavier_conv(rng, c2, c1, 3)),
            ("enc_conv2.bias", np.zeros(c2, dtype=np.float32)),
            ("enc_fc.weight", _xavier_lin(rng, latent_dim, self.flat_dim)),
            ("enc_fc.bias", np.zeros(latent_dim, dtype=np.float32)),
            ("dec_fc.weight", _xavier_lin(rng, self.flat_dim, latent_dim)),
            ("dec_fc.bias", np.zeros(self.flat_dim, dtype=np.float32)),
            ("dec_conv1.weight", _xavier_conv(rng, c1, c2, 3)),
            ("dec_conv1.bias", np.zeros(c1, dtype=np.float32)),
            ("dec_conv2.weight", _xavier_conv(rng, n_features, c1, 3)),
            ("dec_conv2.bias", np.zeros(n_features, dtype=np.float32)),
        ])

    def config_dict(self) -> dict:
        return {
            "arch": "conv_ae",
            "window_size": self.window_size,
            "n_features": self.n_features,
            "c1": self.c1,
            "c2": self.c2,
            "latent_dim": self.latent_dim,
        }

    def num_params(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def state_dict(self) -> StateDict:
        return OrderedDict((k, v.copy()) for k, v in self.params.items())

    def load_state_dict(self, state: StateDict) -> None:
        for k in self.params:
            self.params[k] = state[k].astype(np.float32).copy()

    def forward(self, x: np.ndarray) -> np.ndarray:
        out, _ = self.forward_with_cache(x)
        return out

    def forward_with_cache(self, x: np.ndarray) -> Tuple[np.ndarray, dict]:
        # x: (B, T, C)
        p = self.params
        x_ct = np.transpose(x.astype(np.float32), (0, 2, 1))
        h1_pre, c1_cache = _conv1d_fwd(x_ct, p["enc_conv1.weight"], p["enc_conv1.bias"], stride=2, pad_left=0, pad_right=1)
        h1 = _relu(h1_pre)
        h2_pre, c2_cache = _conv1d_fwd(h1, p["enc_conv2.weight"], p["enc_conv2.bias"], stride=2, pad_left=0, pad_right=1)
        h2 = _relu(h2_pre)
        # Channels-last flatten (B, T/4, c2) -> (B, flat_dim)
        h2_flat = np.transpose(h2, (0, 2, 1)).reshape(x.shape[0], self.flat_dim)
        z_pre = h2_flat @ p["enc_fc.weight"].T + p["enc_fc.bias"]
        z = _relu(z_pre)

        d_pre = z @ p["dec_fc.weight"].T + p["dec_fc.bias"]
        d = _relu(d_pre)
        d_ct = np.transpose(d.reshape(x.shape[0], self.bottleneck_len, self.c2), (0, 2, 1))
        u1 = _upsample2_fwd(d_ct)
        dc1_pre, dc1_cache = _conv1d_fwd(u1, p["dec_conv1.weight"], p["dec_conv1.bias"], stride=1, pad_left=1, pad_right=1)
        dc1 = _relu(dc1_pre)
        u2 = _upsample2_fwd(dc1)
        dc2, dc2_cache = _conv1d_fwd(u2, p["dec_conv2.weight"], p["dec_conv2.bias"], stride=1, pad_left=1, pad_right=1)
        out = np.transpose(dc2, (0, 2, 1))

        cache = {
            "h1_pre": h1_pre, "c1_cache": c1_cache,
            "h2_pre": h2_pre, "c2_cache": c2_cache,
            "h2_flat": h2_flat, "z_pre": z_pre, "z": z,
            "d_pre": d_pre, "dc1_pre": dc1_pre,
            "dc1_cache": dc1_cache, "dc2_cache": dc2_cache,
            "batch_size": x.shape[0],
        }
        return out, cache

    def backward_l1(self, recon: np.ndarray, target: np.ndarray, cache: dict) -> Tuple[float, StateDict]:
        """Exact gradient of mean absolute error (L1Loss)."""
        diff = recon - target
        loss = float(np.mean(np.abs(diff)))
        dout = np.sign(diff).astype(np.float32) / float(diff.size)
        return loss, self.backward_from_dout(dout, cache)

    def backward_from_dout(self, dout: np.ndarray, cache: dict) -> StateDict:
        p = self.params
        grads: StateDict = {}
        bsz = cache["batch_size"]

        ddc2 = np.transpose(dout, (0, 2, 1))
        du2, grads["dec_conv2.weight"], grads["dec_conv2.bias"] = _conv1d_bwd(ddc2, cache["dc2_cache"])
        ddc1 = _upsample2_bwd(du2)
        ddc1_pre = ddc1 * (cache["dc1_pre"] > 0.0)
        du1, grads["dec_conv1.weight"], grads["dec_conv1.bias"] = _conv1d_bwd(ddc1_pre, cache["dc1_cache"])
        dd_ct = _upsample2_bwd(du1)
        dd = np.transpose(dd_ct, (0, 2, 1)).reshape(bsz, self.flat_dim)
        dd_pre = dd * (cache["d_pre"] > 0.0)

        grads["dec_fc.weight"] = dd_pre.T @ cache["z"]
        grads["dec_fc.bias"] = dd_pre.sum(axis=0)
        dz = dd_pre @ p["dec_fc.weight"]
        dz_pre = dz * (cache["z_pre"] > 0.0)

        grads["enc_fc.weight"] = dz_pre.T @ cache["h2_flat"]
        grads["enc_fc.bias"] = dz_pre.sum(axis=0)
        dh2_flat = dz_pre @ p["enc_fc.weight"]
        dh2 = np.transpose(dh2_flat.reshape(bsz, self.bottleneck_len, self.c2), (0, 2, 1))
        dh2_pre = dh2 * (cache["h2_pre"] > 0.0)

        dh1, grads["enc_conv2.weight"], grads["enc_conv2.bias"] = _conv1d_bwd(dh2_pre, cache["c2_cache"])
        dh1_pre = dh1 * (cache["h1_pre"] > 0.0)
        _, grads["enc_conv1.weight"], grads["enc_conv1.bias"] = _conv1d_bwd(dh1_pre, cache["c1_cache"])

        return OrderedDict((k, grads[k].astype(np.float32)) for k in p.keys())


# ---------------------------------------------------------------------------
# 2-Layer LSTM-AE (exact mirror of PyTorch models/architectures.py:LSTMAE)
# ---------------------------------------------------------------------------

def _lstm_layer_fwd(
    x: np.ndarray,
    w_ih: np.ndarray,
    w_hh: np.ndarray,
    b_ih: np.ndarray,
    b_hh: np.ndarray,
) -> Tuple[np.ndarray, list]:
    """x: (B, T, D), w_ih: (4H, D), w_hh: (4H, H) -> (B, T, H)."""
    bsz, t_len, _ = x.shape
    h_dim = w_hh.shape[1]
    h = np.zeros((bsz, h_dim), dtype=np.float32)
    c = np.zeros((bsz, h_dim), dtype=np.float32)
    b = b_ih + b_hh

    outputs = np.empty((bsz, t_len, h_dim), dtype=np.float32)
    caches = []
    for t in range(t_len):
        xt = x[:, t, :]
        gates = xt @ w_ih.T + h @ w_hh.T + b
        i = _sigmoid(gates[:, 0:h_dim])
        f = _sigmoid(gates[:, h_dim : 2 * h_dim])
        g = np.tanh(gates[:, 2 * h_dim : 3 * h_dim])
        o = _sigmoid(gates[:, 3 * h_dim : 4 * h_dim])
        c_next = f * c + i * g
        tanh_c = np.tanh(c_next)
        h_next = o * tanh_c
        outputs[:, t, :] = h_next
        caches.append((xt, h, c, i, f, g, o, tanh_c))
        h, c = h_next, c_next
    return outputs, caches


def _lstm_layer_bwd(
    dh_all: np.ndarray,
    w_ih: np.ndarray,
    w_hh: np.ndarray,
    caches: list,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t_len = len(caches)
    bsz, h_dim = dh_all.shape[0], w_hh.shape[1]
    d_in = w_ih.shape[1]

    dx = np.zeros((bsz, t_len, d_in), dtype=np.float32)
    dw_ih = np.zeros_like(w_ih)
    dw_hh = np.zeros_like(w_hh)
    db = np.zeros(4 * h_dim, dtype=np.float32)
    dh_next = np.zeros((bsz, h_dim), dtype=np.float32)
    dc_next = np.zeros((bsz, h_dim), dtype=np.float32)

    for t in reversed(range(t_len)):
        xt, h_prev, c_prev, i, f, g, o, tanh_c = caches[t]
        dh = dh_all[:, t, :] + dh_next
        do = dh * tanh_c
        dc = dh * o * (1.0 - tanh_c * tanh_c) + dc_next
        di = dc * g
        df = dc * c_prev
        dg = dc * i

        d_gates = np.concatenate([
            di * i * (1.0 - i),
            df * f * (1.0 - f),
            dg * (1.0 - g * g),
            do * o * (1.0 - o),
        ], axis=1)

        dw_ih += d_gates.T @ xt
        dw_hh += d_gates.T @ h_prev
        db += d_gates.sum(axis=0)
        dx[:, t, :] = d_gates @ w_ih
        dh_next = d_gates @ w_hh
        dc_next = dc * f

    return dx, dw_ih, dw_hh, db, db.copy()


class NumpyLSTMAE:
    """2-layer LSTM Encoder-Decoder Autoencoder with exact BPTT."""

    def __init__(
        self,
        window_size: int = 24,
        n_features: int = 3,
        hidden_dim: int = 48,
        latent_dim: int = 16,
        num_layers: int = 2,
        seed: int = 43,
    ) -> None:
        if num_layers != 2:
            raise ValueError("NumpyLSTMAE supports num_layers=2 to match baseline spec.")
        self.window_size = int(window_size)
        self.n_features = int(n_features)
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = int(latent_dim)
        self.num_layers = int(num_layers)

        rng = np.random.default_rng(seed)
        h = self.hidden_dim
        self.params: StateDict = OrderedDict([
            ("enc_lstm.weight_ih_l0", _ortho_or_xavier(rng, 4 * h, n_features)),
            ("enc_lstm.weight_hh_l0", _ortho_or_xavier(rng, 4 * h, h)),
            ("enc_lstm.bias_ih_l0", np.zeros(4 * h, dtype=np.float32)),
            ("enc_lstm.bias_hh_l0", np.zeros(4 * h, dtype=np.float32)),
            ("enc_lstm.weight_ih_l1", _ortho_or_xavier(rng, 4 * h, h)),
            ("enc_lstm.weight_hh_l1", _ortho_or_xavier(rng, 4 * h, h)),
            ("enc_lstm.bias_ih_l1", np.zeros(4 * h, dtype=np.float32)),
            ("enc_lstm.bias_hh_l1", np.zeros(4 * h, dtype=np.float32)),
            ("enc_fc.weight", _xavier_lin(rng, latent_dim, h)),
            ("enc_fc.bias", np.zeros(latent_dim, dtype=np.float32)),
            ("dec_lstm.weight_ih_l0", _ortho_or_xavier(rng, 4 * h, latent_dim)),
            ("dec_lstm.weight_hh_l0", _ortho_or_xavier(rng, 4 * h, h)),
            ("dec_lstm.bias_ih_l0", np.zeros(4 * h, dtype=np.float32)),
            ("dec_lstm.bias_hh_l0", np.zeros(4 * h, dtype=np.float32)),
            ("dec_lstm.weight_ih_l1", _ortho_or_xavier(rng, 4 * h, h)),
            ("dec_lstm.weight_hh_l1", _ortho_or_xavier(rng, 4 * h, h)),
            ("dec_lstm.bias_ih_l1", np.zeros(4 * h, dtype=np.float32)),
            ("dec_lstm.bias_hh_l1", np.zeros(4 * h, dtype=np.float32)),
            ("dec_fc.weight", _xavier_lin(rng, n_features, h)),
            ("dec_fc.bias", np.zeros(n_features, dtype=np.float32)),
        ])

    def config_dict(self) -> dict:
        return {
            "arch": "lstm_ae",
            "window_size": self.window_size,
            "n_features": self.n_features,
            "hidden_dim": self.hidden_dim,
            "latent_dim": self.latent_dim,
            "num_layers": self.num_layers,
        }

    def num_params(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def state_dict(self) -> StateDict:
        return OrderedDict((k, v.copy()) for k, v in self.params.items())

    def load_state_dict(self, state: StateDict) -> None:
        for k in self.params:
            self.params[k] = state[k].astype(np.float32).copy()

    def forward(self, x: np.ndarray) -> np.ndarray:
        out, _ = self.forward_with_cache(x)
        return out

    def forward_with_cache(self, x: np.ndarray) -> Tuple[np.ndarray, dict]:
        p = self.params
        x = x.astype(np.float32)
        e0, c_e0 = _lstm_layer_fwd(x, p["enc_lstm.weight_ih_l0"], p["enc_lstm.weight_hh_l0"], p["enc_lstm.bias_ih_l0"], p["enc_lstm.bias_hh_l0"])
        e1, c_e1 = _lstm_layer_fwd(e0, p["enc_lstm.weight_ih_l1"], p["enc_lstm.weight_hh_l1"], p["enc_lstm.bias_ih_l1"], p["enc_lstm.bias_hh_l1"])
        last_h = e1[:, -1, :]
        z_pre = last_h @ p["enc_fc.weight"].T + p["enc_fc.bias"]
        z = _relu(z_pre)
        rep = np.repeat(z[:, None, :], self.window_size, axis=1)
        d0, c_d0 = _lstm_layer_fwd(rep, p["dec_lstm.weight_ih_l0"], p["dec_lstm.weight_hh_l0"], p["dec_lstm.bias_ih_l0"], p["dec_lstm.bias_hh_l0"])
        d1, c_d1 = _lstm_layer_fwd(d0, p["dec_lstm.weight_ih_l1"], p["dec_lstm.weight_hh_l1"], p["dec_lstm.bias_ih_l1"], p["dec_lstm.bias_hh_l1"])
        out = d1 @ p["dec_fc.weight"].T + p["dec_fc.bias"]
        cache = {"c_e0": c_e0, "c_e1": c_e1, "last_h": last_h, "z_pre": z_pre, "c_d0": c_d0, "c_d1": c_d1, "d1": d1}
        return out, cache

    def backward_l1(self, recon: np.ndarray, target: np.ndarray, cache: dict) -> Tuple[float, StateDict]:
        diff = recon - target
        loss = float(np.mean(np.abs(diff)))
        dout = np.sign(diff).astype(np.float32) / float(diff.size)
        p = self.params
        grads: StateDict = {}

        bsz, t_len, c_out = dout.shape
        d1 = cache["d1"]
        grads["dec_fc.weight"] = dout.reshape(-1, c_out).T @ d1.reshape(-1, self.hidden_dim)
        grads["dec_fc.bias"] = dout.sum(axis=(0, 1))
        dd1 = dout @ p["dec_fc.weight"]

        dd0, grads["dec_lstm.weight_ih_l1"], grads["dec_lstm.weight_hh_l1"], grads["dec_lstm.bias_ih_l1"], grads["dec_lstm.bias_hh_l1"] = _lstm_layer_bwd(
            dd1, p["dec_lstm.weight_ih_l1"], p["dec_lstm.weight_hh_l1"], cache["c_d1"]
        )
        drep, grads["dec_lstm.weight_ih_l0"], grads["dec_lstm.weight_hh_l0"], grads["dec_lstm.bias_ih_l0"], grads["dec_lstm.bias_hh_l0"] = _lstm_layer_bwd(
            dd0, p["dec_lstm.weight_ih_l0"], p["dec_lstm.weight_hh_l0"], cache["c_d0"]
        )
        dz = drep.sum(axis=1)
        dz_pre = dz * (cache["z_pre"] > 0.0)
        grads["enc_fc.weight"] = dz_pre.T @ cache["last_h"]
        grads["enc_fc.bias"] = dz_pre.sum(axis=0)
        dlast_h = dz_pre @ p["enc_fc.weight"]

        de1 = np.zeros((bsz, t_len, self.hidden_dim), dtype=np.float32)
        de1[:, -1, :] = dlast_h
        de0, grads["enc_lstm.weight_ih_l1"], grads["enc_lstm.weight_hh_l1"], grads["enc_lstm.bias_ih_l1"], grads["enc_lstm.bias_hh_l1"] = _lstm_layer_bwd(
            de1, p["enc_lstm.weight_ih_l1"], p["enc_lstm.weight_hh_l1"], cache["c_e1"]
        )
        _, grads["enc_lstm.weight_ih_l0"], grads["enc_lstm.weight_hh_l0"], grads["enc_lstm.bias_ih_l0"], grads["enc_lstm.bias_hh_l0"] = _lstm_layer_bwd(
            de0, p["enc_lstm.weight_ih_l0"], p["enc_lstm.weight_hh_l0"], cache["c_e0"]
        )

        return loss, OrderedDict((k, grads[k].astype(np.float32)) for k in p.keys())


# ---------------------------------------------------------------------------
# Optimizers & checkpoint helpers
# ---------------------------------------------------------------------------

def clip_grad_norm_(grads: StateDict, max_norm: float) -> None:
    sq = sum(float(np.sum(g * g)) for g in grads.values())
    norm = np.sqrt(sq)
    if norm > max_norm and norm > 0.0:
        scale = float(max_norm / (norm + 1e-6))
        for k in grads:
            grads[k] = grads[k] * scale


class NumpyAdam:
    def __init__(self, params: StateDict, lr: float = 1.5e-3, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: StateDict, grads: StateDict) -> None:
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t
        for k in params:
            g = grads[k]
            self.m[k] = self.beta1 * self.m[k] + (1.0 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1.0 - self.beta2) * (g * g)
            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class NumpySGD:
    def __init__(self, params: StateDict, lr: float = 0.04, momentum: float = 0.2) -> None:
        self.lr = lr
        self.momentum = momentum
        self.v = {k: np.zeros_like(val) for k, val in params.items()}

    def step(self, params: StateDict, grads: StateDict) -> None:
        for k in params:
            self.v[k] = self.momentum * self.v[k] + grads[k]
            params[k] -= self.lr * self.v[k]


def save_numpy_checkpoint(npz_path: Path, config: dict, state_dict: StateDict, meta: dict) -> None:
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npz_path, **state_dict)
    meta_path = npz_path.with_suffix(".json")
    payload = {"config": config, **meta}
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_numpy_checkpoint(npz_path: Path) -> Tuple[dict, StateDict, dict]:
    meta = json.loads(npz_path.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(npz_path) as data:
        state = OrderedDict((k, data[k].astype(np.float32)) for k in data.files)
    return meta["config"], state, meta


def build_numpy_model(config: dict, seed: int = 42):
    arch = config["arch"]
    if arch == "conv_ae":
        return NumpyConvAE(
            window_size=config["window_size"],
            n_features=config["n_features"],
            c1=config.get("c1", 32),
            c2=config.get("c2", 16),
            latent_dim=config.get("latent_dim", 16),
            seed=seed,
        )
    if arch == "lstm_ae":
        return NumpyLSTMAE(
            window_size=config["window_size"],
            n_features=config["n_features"],
            hidden_dim=config.get("hidden_dim", 48),
            latent_dim=config.get("latent_dim", 16),
            num_layers=config.get("num_layers", 2),
            seed=seed,
        )
    raise ValueError(f"Unknown arch: {arch}")


def eval_window_mae_np(model, x: np.ndarray, batch_size: int = 128) -> np.ndarray:
    errs = []
    for i in range(0, len(x), batch_size):
        xb = x[i : i + batch_size]
        recon = model.forward(xb)
        errs.append(np.mean(np.abs(recon - xb), axis=(1, 2)))
    return np.concatenate(errs, axis=0)


def eval_window_rmse_np(model, x: np.ndarray, batch_size: int = 128) -> np.ndarray:
    errs = []
    for i in range(0, len(x), batch_size):
        xb = x[i : i + batch_size]
        recon = model.forward(xb)
        errs.append(np.sqrt(np.mean((recon - xb) ** 2, axis=(1, 2))))
    return np.concatenate(errs, axis=0)
