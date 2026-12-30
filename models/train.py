"""Baseline training script for MicroFed-AD (Conv-AE & LSTM-AE).

Trains both autoencoders strictly on normal industrial telemetry windows (window=24),
computes validation MAE (reference target: Conv-AE ~0.0423), evaluates anomaly
detection performance on the held-out test set, saves trained weights, normalization
parameters, reports/training_metrics.json, and reports/loss_curves.png.

Usage:
    python models/train.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.data_pipeline import SEED, WINDOW_SIZE, generate_sample_csvs, prepare_datasets
from models.numpy_ae import AdamOptimizer, build_numpy_model

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
REFERENCE_CONV_AE_VAL_MAE = 0.0423


def reconstruction_errors(
    model, X: np.ndarray, batch_size: int = 128
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (window_mean_mae, last_step_mae, reconstructed_array)."""
    preds = []
    for i in range(0, len(X), batch_size):
        preds.append(model.forward(X[i : i + batch_size]))
    X_hat = np.concatenate(preds, axis=0)
    abs_err = np.abs(X_hat - X)
    win_mae = abs_err.mean(axis=(1, 2))
    last_mae = abs_err[:, -1, :].mean(axis=1)
    return win_mae, last_mae, X_hat


def train_single_model(
    model_name: str,
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int = SEED,
) -> Dict:
    """Train one autoencoder strictly on normal windows and evaluate."""
    rng = np.random.default_rng(seed)
    n_features = X_train.shape[2]
    model = build_numpy_model(
        model_name, n_features=n_features, window_size=X_train.shape[1], seed=seed
    )
    opt = AdamOptimizer(model.params, lr=lr)

    train_loss_hist = []
    val_loss_hist = []
    val_mae_hist = []
    best_val_mae = float("inf")
    best_params = {k: v.copy() for k, v in model.params.items()}

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        # Gentle cosine learning rate schedule for tighter convergence
        cos_factor = 0.5 * (1.0 + np.cos(np.pi * (epoch - 1) / max(1, epochs)))
        opt.lr = lr * (0.15 + 0.85 * cos_factor)

        perm = rng.permutation(len(X_train))
        batch_losses = []
        for i in range(0, len(X_train), batch_size):
            xb = X_train[perm[i : i + batch_size]]
            loss, grads = model.loss_and_grads(xb)
            opt.step(model.params, grads)
            batch_losses.append(loss)

        train_mse = float(np.mean(batch_losses))
        val_win_mae, _, val_hat = reconstruction_errors(model, X_val)
        val_mse = float(np.mean((val_hat - X_val) ** 2))
        val_mae = float(np.mean(val_win_mae))

        train_loss_hist.append(train_mse)
        val_loss_hist.append(val_mse)
        val_mae_hist.append(val_mae)

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_params = {k: v.copy() for k, v in model.params.items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"  [{model_name.upper()}] Epoch {epoch:02d}/{epochs} | "
                f"train_mse={train_mse:.5f} | val_mse={val_mse:.5f} | val_mae={val_mae:.5f}"
            )

    train_time_s = time.perf_counter() - t0
    model.params.update(best_params)

    # Save weights
    ckpt_name = model_name.replace("-", "_") + ".npz"
    ckpt_path = MODELS_DIR / ckpt_name
    model.save(ckpt_path)

    # Final validation errors & threshold (95th percentile of normal val errors)
    val_win_mae, val_last_mae, _ = reconstruction_errors(model, X_val)
    test_win_mae, test_last_mae, _ = reconstruction_errors(model, X_test)

    # Default online threshold uses 95th percentile of normal validation last-step MAE
    # (and we also record window-mean threshold for full transparency).
    thr_win_95 = float(np.percentile(val_win_mae, 95))
    thr_last_95 = float(np.percentile(val_last_mae, 95))
    y_pred_last = (test_last_mae >= thr_last_95).astype(int)
    y_pred_win = (test_win_mae >= thr_win_95).astype(int)

    metrics = {
        "model_name": model_name,
        "checkpoint": str(ckpt_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "parameters": model.count_parameters(),
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "train_time_s": round(train_time_s, 3),
        "val_mae": round(float(np.mean(val_win_mae)), 6),
        "val_last_step_mae": round(float(np.mean(val_last_mae)), 6),
        "val_std_mae": round(float(np.std(val_win_mae)), 6),
        "val_p95_window_threshold": round(thr_win_95, 6),
        "val_p95_last_step_threshold": round(thr_last_95, 6),
        "test_normal_mean_mae": round(float(np.mean(test_win_mae[y_test == 0])), 6),
        "test_anomaly_mean_mae": round(float(np.mean(test_win_mae[y_test == 1])), 6),
        "test_normal_last_mae": round(float(np.mean(test_last_mae[y_test == 0])), 6),
        "test_anomaly_last_mae": round(float(np.mean(test_last_mae[y_test == 1])), 6),
        "roc_auc_window_mae": round(float(roc_auc_score(y_test, test_win_mae)), 4),
        "roc_auc_last_step_mae": round(float(roc_auc_score(y_test, test_last_mae)), 4),
        "precision_last_step": round(
            float(precision_score(y_test, y_pred_last, zero_division=0)), 4
        ),
        "recall_last_step": round(
            float(recall_score(y_test, y_pred_last, zero_division=0)), 4
        ),
        "f1_last_step": round(
            float(f1_score(y_test, y_pred_last, zero_division=0)), 4
        ),
        "f1_window_mae": round(
            float(f1_score(y_test, y_pred_win, zero_division=0)), 4
        ),
        "history": {
            "train_mse": [round(v, 6) for v in train_loss_hist],
            "val_mse": [round(v, 6) for v in val_loss_hist],
            "val_mae": [round(v, 6) for v in val_mae_hist],
        },
    }
    return metrics


def save_loss_curves(conv_metrics: Dict, lstm_metrics: Dict, out_path: Path) -> None:
    """Plot side-by-side training MSE & validation MAE loss curves."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150)

    e_conv = range(1, len(conv_metrics["history"]["train_mse"]) + 1)
    e_lstm = range(1, len(lstm_metrics["history"]["train_mse"]) + 1)

    # Panel 1: MSE Loss Curves
    ax = axes[0]
    ax.plot(e_conv, conv_metrics["history"]["train_mse"], label="Conv-AE Train MSE", color="#0f766e", lw=2)
    ax.plot(e_conv, conv_metrics["history"]["val_mse"], "--", label="Conv-AE Val MSE", color="#14b8a6", lw=2)
    ax.plot(e_lstm, lstm_metrics["history"]["train_mse"], label="LSTM-AE Train MSE", color="#4338ca", lw=2)
    ax.plot(e_lstm, lstm_metrics["history"]["val_mse"], "--", label="LSTM-AE Val MSE", color="#818cf8", lw=2)
    ax.set_title("Reconstruction MSE Loss (Normal Data Only)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel 2: Validation MAE vs Target Reference
    ax = axes[1]
    ax.plot(e_conv, conv_metrics["history"]["val_mae"], label=f"Conv-AE Val MAE (best: {conv_metrics['val_mae']:.4f})", color="#0f766e", lw=2.2)
    ax.plot(e_lstm, lstm_metrics["history"]["val_mae"], label=f"LSTM-AE Val MAE (best: {lstm_metrics['val_mae']:.4f})", color="#4338ca", lw=2.2)
    ax.axhline(
        REFERENCE_CONV_AE_VAL_MAE,
        color="#dc2626",
        linestyle=":",
        lw=1.8,
        label=f"Reference Conv-AE Target ({REFERENCE_CONV_AE_VAL_MAE:.4f})",
    )
    ax.set_title("Validation MAE Convergence", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation MAE (Normalized)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    fig.suptitle("MicroFed-AD Baseline Autoencoder Training (UCI AI4I 2020)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== MicroFed-AD Task 1: Data Pipeline & Baseline Training ===")
    data = prepare_datasets(window_size=WINDOW_SIZE, stride=1, seed=SEED, save_norm=True)
    generate_sample_csvs(data["df"])
    print("Dataset counts:", json.dumps(data["counts"], indent=2))

    X_train = data["X_train"]
    X_val = data["X_val"]
    X_test = data["X_test"]
    y_test = data["y_test"]

    print("\nTraining Conv-AE (pure-NumPy backend; PyTorch DLL blocked by Windows App Control)...")
    conv_metrics = train_single_model(
        "conv-ae",
        X_train,
        X_val,
        X_test,
        y_test,
        epochs=55,
        batch_size=128,
        lr=4e-3,
        seed=SEED,
    )

    print("\nTraining LSTM-AE...")
    lstm_metrics = train_single_model(
        "lstm-ae",
        X_train,
        X_val,
        X_test,
        y_test,
        epochs=45,
        batch_size=128,
        lr=6e-3,
        seed=SEED,
    )

    report = {
        "project": "MicroFed-AD",
        "dataset": "UCI AI4I 2020 Predictive Maintenance (Dataset ID: 601)",
        "window_size": WINDOW_SIZE,
        "n_features": int(X_train.shape[2]),
        "feature_cols": data["feature_cols"],
        "seed": SEED,
        "backend": "Pure-NumPy analytical backprop + Adam (PyTorch DLL blocked by Windows Application Control WinError 4551; PyTorch nn.Module definitions also included in models/architectures.py)",
        "reference_conv_ae_val_mae": REFERENCE_CONV_AE_VAL_MAE,
        "dataset_counts": data["counts"],
        "models": {
            "conv-ae": conv_metrics,
            "lstm-ae": lstm_metrics,
        },
    }

    metrics_path = REPORTS_DIR / "training_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    curves_path = REPORTS_DIR / "loss_curves.png"
    save_loss_curves(conv_metrics, lstm_metrics, curves_path)

    print("\n=== Training Complete ===")
    print(f"Conv-AE Validation MAE: {conv_metrics['val_mae']:.5f} (ref: {REFERENCE_CONV_AE_VAL_MAE:.4f}) | Last-Step AUC: {conv_metrics['roc_auc_last_step_mae']:.4f}")
    print(f"LSTM-AE Validation MAE: {lstm_metrics['val_mae']:.5f} | Last-Step AUC: {lstm_metrics['roc_auc_last_step_mae']:.4f}")
    print(f"Saved: {metrics_path}")
    print(f"Saved: {curves_path}")


if __name__ == "__main__":
    main()
