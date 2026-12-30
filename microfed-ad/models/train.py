"""Baseline training script for MicroFed-AD autoencoders (Conv-AE and LSTM-AE).

Automatically uses PyTorch when available, or falls back transparently to the
exact mirror pure-NumPy backend (`models/numpy_backend.py`) when native `torch`
binaries are blocked by OS Application Control (e.g., Windows WinError 4551).

Trains strictly on NORMAL equipment data using fixed random seeds, computes
validation MAE/RMSE and labeled test anomaly detection metrics (ROC-AUC, PR-AUC,
F1, precision, recall), saves model weights and MinMax scaler parameters, and
exports training curves.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.dataset import fit_minmax_scaler, infer_feature_cols, load_grouped_windows
from data.generate_dataset import generate_all
from models.numpy_backend import (
    NumpyAdam,
    NumpyConvAE,
    NumpyLSTMAE,
    clip_grad_norm_,
    eval_window_mae_np,
    eval_window_rmse_np,
    save_numpy_checkpoint,
)

# Detect PyTorch runtime availability (gracefully handle DLL / WDAC policy blocks)
TORCH_AVAILABLE = False
TORCH_UNAVAILABLE_REASON = ""
try:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    from torch.utils.data import DataLoader, TensorDataset  # type: ignore
    from models.architectures import ConvAE, LSTMAE, count_parameters
    TORCH_AVAILABLE = True
except Exception as exc:  # pragma: no cover
    TORCH_UNAVAILABLE_REASON = f"{type(exc).__name__}: {exc}"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if TORCH_AVAILABLE:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def window_mae(model, x: np.ndarray, device=None, batch_size: int = 128) -> np.ndarray:
    """Unified per-window MAE helper for both PyTorch and NumPy models."""
    if TORCH_AVAILABLE and isinstance(model, nn.Module):
        model.eval()
        errs = []
        with torch.no_grad():
            for i in range(0, len(x), batch_size):
                xb = torch.from_numpy(x[i : i + batch_size]).to(device)
                recon = model(xb)
                errs.append(torch.mean(torch.abs(recon - xb), dim=(1, 2)).cpu().numpy())
        return np.concatenate(errs, axis=0)
    return eval_window_mae_np(model, x, batch_size=batch_size)


def _train_one_numpy(
    model_name: str,
    model,
    x_train: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    ckpt_dir: Path,
) -> dict:
    rng = np.random.default_rng(seed)
    opt = NumpyAdam(model.params, lr=lr)
    history = {"train_mae": [], "val_mae": []}
    best_val = float("inf")
    best_state = None
    t0 = time.perf_counter()

    n_train = len(x_train)
    for epoch in range(1, epochs + 1):
        perm = rng.permutation(n_train)
        batch_losses = []
        for s in range(0, n_train, batch_size):
            xb = x_train[perm[s : s + batch_size]]
            recon, cache = model.forward_with_cache(xb)
            loss, grads = model.backward_l1(recon, xb, cache)
            clip_grad_norm_(grads, max_norm=1.0)
            opt.step(model.params, grads)
            batch_losses.append(loss)

        train_loss = float(np.mean(batch_losses))
        val_loss = float(np.mean(eval_window_mae_np(model, x_val)))
        history["train_mae"].append(round(train_loss, 6))
        history["val_mae"].append(round(val_loss, 6))

        if val_loss < best_val:
            best_val = val_loss
            best_state = model.state_dict()

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"[{model_name}] Epoch {epoch:03d}/{epochs:03d} | train_mae={train_loss:.5f} | val_mae={val_loss:.5f}")

    train_seconds = time.perf_counter() - t0
    model.load_state_dict(best_state)

    val_mae_arr = eval_window_mae_np(model, x_val)
    val_rmse_arr = eval_window_rmse_np(model, x_val)
    thr_3sigma = float(np.mean(val_mae_arr) + 3.0 * np.std(val_mae_arr))
    thr_p99 = float(np.percentile(val_mae_arr, 99))

    test_mae_arr = eval_window_mae_np(model, x_test)
    preds = (test_mae_arr >= thr_3sigma).astype(np.int64)
    roc_auc = float(roc_auc_score(y_test, test_mae_arr))
    pr_auc = float(average_precision_score(y_test, test_mae_arr))
    f1 = float(f1_score(y_test, preds, zero_division=0))
    precision = float(precision_score(y_test, preds, zero_division=0))
    recall = float(recall_score(y_test, preds, zero_division=0))

    n_params = model.num_params()
    fp32_size_kb = (n_params * 4) / 1024.0

    ckpt_path = ckpt_dir / f"{model_name}_best.npz"
    save_numpy_checkpoint(
        ckpt_path,
        model.config_dict(),
        best_state,
        meta={
            "model_name": model_name,
            "backend": "numpy_mirror_of_pytorch",
            "threshold_3sigma": thr_3sigma,
            "threshold_p99": thr_p99,
            "val_mae": float(np.mean(val_mae_arr)),
            "val_rmse": float(np.mean(val_rmse_arr)),
        },
    )

    metrics = {
        "model_name": model_name,
        "backend": "numpy_mirror_of_pytorch",
        "config": model.config_dict(),
        "params": n_params,
        "fp32_weights_kb": round(fp32_size_kb, 3),
        "train_time_sec": round(train_seconds, 3),
        "best_val_mae": round(float(np.mean(val_mae_arr)), 6),
        "val_mae_std": round(float(np.std(val_mae_arr)), 6),
        "val_rmse": round(float(np.mean(val_rmse_arr)), 6),
        "threshold_3sigma": round(thr_3sigma, 6),
        "threshold_p99": round(thr_p99, 6),
        "test_roc_auc": round(roc_auc, 6),
        "test_pr_auc": round(pr_auc, 6),
        "test_f1": round(f1, 6),
        "test_precision": round(precision, 6),
        "test_recall": round(recall, 6),
        "checkpoint": str(ckpt_path.relative_to(ROOT)),
        "history": history,
    }
    print(
        f"[{model_name}] DONE | params={n_params:,} | val_MAE={metrics['best_val_mae']:.5f} "
        f"| thr(3sig)={thr_3sigma:.5f} | ROC-AUC={roc_auc:.4f} | F1={f1:.4f} | time={train_seconds:.2f}s"
    )
    return metrics


def _train_one_torch(
    model_name: str,
    model,
    x_train: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    ckpt_dir: Path,
) -> dict:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.L1Loss()

    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_train)), batch_size=batch_size, shuffle=True, generator=gen)

    history = {"train_mae": [], "val_mae": []}
    best_val = float("inf")
    best_state = None
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        batch_losses = []
        for (xb,) in loader:
            xb = xb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), xb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            batch_losses.append(float(loss.item()))

        train_loss = float(np.mean(batch_losses))
        val_loss = float(np.mean(window_mae(model, x_val, device=device)))
        history["train_mae"].append(round(train_loss, 6))
        history["val_mae"].append(round(val_loss, 6))

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"[{model_name}] Epoch {epoch:03d}/{epochs:03d} | train_mae={train_loss:.5f} | val_mae={val_loss:.5f}")

    train_seconds = time.perf_counter() - t0
    model.load_state_dict(best_state)
    val_mae_arr = window_mae(model, x_val, device=device)
    with torch.no_grad():
        val_recon = model(torch.from_numpy(x_val).to(device)).cpu().numpy()
    val_rmse_arr = np.sqrt(np.mean((val_recon - x_val) ** 2, axis=(1, 2)))
    thr_3sigma = float(np.mean(val_mae_arr) + 3.0 * np.std(val_mae_arr))
    thr_p99 = float(np.percentile(val_mae_arr, 99))

    test_mae_arr = window_mae(model, x_test, device=device)
    preds = (test_mae_arr >= thr_3sigma).astype(np.int64)
    roc_auc = float(roc_auc_score(y_test, test_mae_arr))
    pr_auc = float(average_precision_score(y_test, test_mae_arr))
    f1 = float(f1_score(y_test, preds, zero_division=0))
    precision = float(precision_score(y_test, preds, zero_division=0))
    recall = float(recall_score(y_test, preds, zero_division=0))

    n_params = count_parameters(model)
    fp32_size_kb = (n_params * 4) / 1024.0

    ckpt_pt = ckpt_dir / f"{model_name}_best.pt"
    torch.save(
        {
            "model_name": model_name,
            "config": model.config_dict(),
            "state_dict": best_state,
            "threshold_3sigma": thr_3sigma,
            "threshold_p99": thr_p99,
            "val_mae": float(np.mean(val_mae_arr)),
            "val_rmse": float(np.mean(val_rmse_arr)),
        },
        ckpt_pt,
    )
    # Also save portable NPZ copy for direct FlatBuffer compilation
    save_numpy_checkpoint(
        ckpt_dir / f"{model_name}_best.npz",
        model.config_dict(),
        {k: v.numpy() for k, v in best_state.items()},
        meta={
            "model_name": model_name,
            "backend": "pytorch",
            "threshold_3sigma": thr_3sigma,
            "threshold_p99": thr_p99,
            "val_mae": float(np.mean(val_mae_arr)),
            "val_rmse": float(np.mean(val_rmse_arr)),
        },
    )

    metrics = {
        "model_name": model_name,
        "backend": "pytorch",
        "config": model.config_dict(),
        "params": n_params,
        "fp32_weights_kb": round(fp32_size_kb, 3),
        "train_time_sec": round(train_seconds, 3),
        "best_val_mae": round(float(np.mean(val_mae_arr)), 6),
        "val_mae_std": round(float(np.std(val_mae_arr)), 6),
        "val_rmse": round(float(np.mean(val_rmse_arr)), 6),
        "threshold_3sigma": round(thr_3sigma, 6),
        "threshold_p99": round(thr_p99, 6),
        "test_roc_auc": round(roc_auc, 6),
        "test_pr_auc": round(pr_auc, 6),
        "test_f1": round(f1, 6),
        "test_precision": round(precision, 6),
        "test_recall": round(recall, 6),
        "checkpoint": str(ckpt_pt.relative_to(ROOT)),
        "history": history,
    }
    print(
        f"[{model_name}] DONE | params={n_params:,} | val_MAE={metrics['best_val_mae']:.5f} "
        f"| thr(3sig)={thr_3sigma:.5f} | ROC-AUC={roc_auc:.4f} | F1={f1:.4f} | time={train_seconds:.2f}s"
    )
    return metrics


def plot_training_curves(results: dict[str, dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=140)
    colors = {"conv_ae": "#1f77b4", "lstm_ae": "#d62728"}
    labels = {"conv_ae": "Conv-AE", "lstm_ae": "LSTM-AE"}

    for name, res in results.items():
        epochs = np.arange(1, len(res["history"]["train_mae"]) + 1)
        c = colors.get(name, "#333333")
        lbl = labels.get(name, name)
        ax.plot(epochs, res["history"]["train_mae"], linestyle="--", color=c, alpha=0.65, label=f"{lbl} Train MAE")
        ax.plot(epochs, res["history"]["val_mae"], linestyle="-", color=c, linewidth=2.0, label=f"{lbl} Val MAE")

    ax.axhline(0.0423, color="#2ca02c", linestyle=":", linewidth=1.6, label="Paper Ref Conv-AE MAE (0.0423)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Absolute Error (Normalized [0, 1])")
    ax.set_title("MicroFed-AD Baseline Autoencoder Training Curves")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[PLOT] Saved training curves to {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train baseline Conv-AE and LSTM-AE models for MicroFed-AD.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--train-csv", type=Path, default=None)
    parser.add_argument("--val-csv", type=Path, default=None)
    parser.add_argument("--test-csv", type=Path, default=None)
    parser.add_argument("--feature-cols", nargs="+", default=None)
    parser.add_argument("--model", choices=["conv_ae", "lstm_ae", "both"], default="both")
    parser.add_argument("--window-size", type=int, default=24)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--epochs-conv", type=int, default=45)
    parser.add_argument("--epochs-lstm", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backend", choices=["auto", "pytorch", "numpy"], default="auto")
    parser.add_argument("--ckpt-dir", type=Path, default=ROOT / "models" / "checkpoints")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    use_torch = (args.backend == "pytorch") or (args.backend == "auto" and TORCH_AVAILABLE)
    if args.backend == "pytorch" and not TORCH_AVAILABLE:
        raise RuntimeError(f"PyTorch backend requested but unavailable: {TORCH_UNAVAILABLE_REASON}")

    if use_torch:
        print("[BACKEND] Using PyTorch training engine")
    else:
        print("[BACKEND] PyTorch DLL unavailable on this host -> using exact mirror pure-NumPy backend")
        if TORCH_UNAVAILABLE_REASON:
            print(f"[BACKEND] Reason: {TORCH_UNAVAILABLE_REASON}")

    train_csv = args.train_csv or (args.data_dir / "equipment_normal_train.csv")
    val_csv = args.val_csv or (args.data_dir / "equipment_normal_val.csv")
    test_csv = args.test_csv or (args.data_dir / "equipment_test_mixed.csv")

    if not train_csv.exists():
        print("[DATA] Raw CSVs not found; generating deterministic synthetic bearing dataset...")
        generate_all(args.data_dir, seed=args.seed)

    df_train = pd.read_csv(train_csv)
    df_train_normal = df_train[df_train["label"] == 0].reset_index(drop=True) if "label" in df_train.columns else df_train
    feature_cols = infer_feature_cols(df_train_normal, args.feature_cols)
    scaler = fit_minmax_scaler(df_train_normal, feature_cols, window_size=args.window_size)

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    scaler_path = args.ckpt_dir / "scaler_params.json"
    scaler.save(scaler_path)

    x_train, _, _ = load_grouped_windows(train_csv, scaler, window_size=args.window_size, stride=args.stride, normal_only=True)
    x_val, _, _ = load_grouped_windows(val_csv, scaler, window_size=args.window_size, stride=1, normal_only=True)
    x_test, y_test, _ = load_grouped_windows(test_csv, scaler, window_size=args.window_size, stride=1, normal_only=False, label_mode="majority")

    print(f"[DATA] Features: {feature_cols} | window={args.window_size}")
    print(f"[DATA] Windows -> train={x_train.shape}, val={x_val.shape}, test={x_test.shape} (test anomaly ratio={y_test.mean():.3f})")

    results = {}
    if args.model in ("conv_ae", "both"):
        if use_torch:
            m = ConvAE(window_size=args.window_size, n_features=len(feature_cols), c1=32, c2=16, latent_dim=16)
            results["conv_ae"] = _train_one_torch("conv_ae", m, x_train, x_val, x_test, y_test, args.epochs_conv, args.batch_size, args.lr, args.seed, args.ckpt_dir)
        else:
            m = NumpyConvAE(window_size=args.window_size, n_features=len(feature_cols), c1=32, c2=16, latent_dim=16, seed=args.seed)
            results["conv_ae"] = _train_one_numpy("conv_ae", m, x_train, x_val, x_test, y_test, args.epochs_conv, args.batch_size, args.lr, args.seed, args.ckpt_dir)

    if args.model in ("lstm_ae", "both"):
        lstm_lr = max(args.lr, 4.0e-3)
        if use_torch:
            m = LSTMAE(window_size=args.window_size, n_features=len(feature_cols), hidden_dim=48, latent_dim=16, num_layers=2)
            results["lstm_ae"] = _train_one_torch("lstm_ae", m, x_train, x_val, x_test, y_test, args.epochs_lstm, args.batch_size, lstm_lr, args.seed + 1, args.ckpt_dir)
        else:
            m = NumpyLSTMAE(window_size=args.window_size, n_features=len(feature_cols), hidden_dim=48, latent_dim=16, num_layers=2, seed=args.seed + 1)
            results["lstm_ae"] = _train_one_numpy("lstm_ae", m, x_train, x_val, x_test, y_test, args.epochs_lstm, args.batch_size, lstm_lr, args.seed + 1, args.ckpt_dir)

    metrics_path = args.ckpt_dir / "training_metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_training_curves(results, ROOT / "reports" / "baseline_training_curves.png")
    print(f"[SAVE] Metrics written to {metrics_path}")
    print(f"[SAVE] Scaler params written to {scaler_path}")


if __name__ == "__main__":
    main()
