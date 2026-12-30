"""Federated Learning simulation layer for MicroFed-AD (FedAvg, FedProx, FedNAG).

Simulates 4 heterogeneous industrial edge clients partitioned by real UCI AI4I 2020
machine product quality tiers and ambient operating regimes (non-IID distribution).
Each client trains ONLY on its local normal data without sharing raw sensor logs.

Strategies compared:
  - FedAvg: weighted average of client parameter updates (McMahan et al., 2017)
  - FedProx: adds proximal regularizer (mu/2) * ||w - w_global||^2 to mitigate
             non-IID client drift (Li et al., 2020)
  - FedNAG: server-side Nesterov Accelerated Gradient momentum for faster,
            smoother convergence under heterogeneous updates

Outputs:
  - reports/federated_comparison.csv
  - reports/federated_rounds.json
  - reports/federated_comparison.png

Usage:
    python federated/simulate.py
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.data_pipeline import SEED, WINDOW_SIZE, prepare_datasets
from models.numpy_ae import AdamOptimizer, ConvAENumpy

REPORTS_DIR = PROJECT_ROOT / "reports"


def create_non_iid_clients(
    X_train: np.ndarray, train_types: np.ndarray, n_clients: int = 4
) -> List[Dict]:
    """Partition normal training windows into 4 non-IID industrial client fleets.

    Non-IID skew is driven by real machine tier (L / M / H) and ambient air temperature
    quantile (column 0 after scaling), reflecting distinct factory floors/climates.
    """
    mean_air_temp = X_train[:, :, 0].mean(axis=1)
    median_temp = float(np.median(mean_air_temp))

    idx_l_cool = np.where((train_types == "L") & (mean_air_temp <= median_temp))[0]
    idx_l_warm = np.where((train_types == "L") & (mean_air_temp > median_temp))[0]
    idx_m = np.where(train_types == "M")[0]
    idx_h = np.where(train_types == "H")[0]

    specs = [
        ("Client 1 (L-Tier, Cooler)", idx_l_cool),
        ("Client 2 (L-Tier, Warmer)", idx_l_warm),
        ("Client 3 (M-Tier, Mixed)", idx_m),
        ("Client 4 (H-Tier, Precision)", idx_h),
    ]
    clients = []
    for name, idx in specs[:n_clients]:
        clients.append(
            {
                "name": name,
                "X": X_train[idx],
                "n_samples": int(len(idx)),
                "mean_air_temp_norm": round(float(mean_air_temp[idx].mean()), 4),
            }
        )
    return clients


def _eval_model(
    model: ConvAENumpy, X_val: np.ndarray, X_test: np.ndarray, y_test: np.ndarray
) -> Dict:
    val_hat = model.forward(X_val)
    val_err = np.abs(val_hat - X_val)
    val_win_mae = float(val_err.mean())
    val_last_mae = val_err[:, -1, :].mean(axis=1)
    thr_last = float(np.percentile(val_last_mae, 95))

    test_hat = model.forward(X_test)
    test_err = np.abs(test_hat - X_test)
    test_last_mae = test_err[:, -1, :].mean(axis=1)
    preds = (test_last_mae >= thr_last).astype(int)

    return {
        "val_mae": round(val_win_mae, 6),
        "test_normal_last_mae": round(float(test_last_mae[y_test == 0].mean()), 6),
        "test_anomaly_last_mae": round(float(test_last_mae[y_test == 1].mean()), 6),
        "roc_auc_last_step": round(float(roc_auc_score(y_test, test_last_mae)), 4),
        "f1_last_step": round(float(f1_score(y_test, preds, zero_division=0)), 4),
    }


def _train_local_client(
    global_params: Dict[str, np.ndarray],
    X_client: np.ndarray,
    n_features: int,
    window_size: int,
    local_epochs: int,
    batch_size: int,
    lr: float,
    mu_prox: float,
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    """Run local SGD/Adam updates on one client with optional FedProx regularization."""
    local_model = ConvAENumpy(n_features=n_features, window_size=window_size, seed=0)
    local_model.params = {k: v.copy() for k, v in global_params.items()}
    anchor = {k: v.copy() for k, v in global_params.items()}
    opt = AdamOptimizer(local_model.params, lr=lr)

    for _ in range(local_epochs):
        perm = rng.permutation(len(X_client))
        for i in range(0, len(X_client), batch_size):
            xb = X_client[perm[i : i + batch_size]]
            _, grads = local_model.loss_and_grads(xb)
            if mu_prox > 0.0:
                for k in grads:
                    grads[k] = grads[k] + mu_prox * (local_model.params[k] - anchor[k])
            opt.step(local_model.params, grads)
    return local_model.params


def run_federated_strategy(
    strategy: str,
    clients: List[Dict],
    X_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    rounds: int = 18,
    local_epochs: int = 2,
    batch_size: int = 64,
    lr: float = 3e-3,
    mu_prox: float = 0.05,
    nag_beta: float = 0.6,
    server_lr: float = 1.0,
    seed: int = SEED,
) -> Tuple[Dict, List[Dict]]:
    """Simulate one federated aggregation strategy over identical initialization."""
    rng = np.random.default_rng(seed)
    n_features = X_val.shape[2]
    window_size = X_val.shape[1]

    global_model = ConvAENumpy(n_features=n_features, window_size=window_size, seed=seed)
    velocity = {k: np.zeros_like(v) for k, v in global_model.params.items()}
    total_samples = sum(c["n_samples"] for c in clients)

    round_history = []
    for r in range(1, rounds + 1):
        # FedNAG lookahead point for gradient evaluation at clients
        if strategy == "FedNAG":
            client_init = {
                k: global_model.params[k] + nag_beta * velocity[k]
                for k in global_model.params
            }
        else:
            client_init = {k: v.copy() for k, v in global_model.params.items()}

        # Collect local updates from all clients
        delta_agg = {k: np.zeros_like(v) for k, v in global_model.params.items()}
        for c in clients:
            weight = c["n_samples"] / total_samples
            local_params = _train_local_client(
                client_init,
                c["X"],
                n_features=n_features,
                window_size=window_size,
                local_epochs=local_epochs,
                batch_size=batch_size,
                lr=lr,
                mu_prox=mu_prox if strategy == "FedProx" else 0.0,
                rng=rng,
            )
            for k in delta_agg:
                delta_agg[k] += weight * (local_params[k] - client_init[k])

        # Server aggregation step
        if strategy == "FedNAG":
            for k in global_model.params:
                velocity[k] = nag_beta * velocity[k] + server_lr * delta_agg[k]
                global_model.params[k] = global_model.params[k] + velocity[k]
        else:
            for k in global_model.params:
                global_model.params[k] = client_init[k] + server_lr * delta_agg[k]

        ev = _eval_model(global_model, X_val, X_test, y_test)
        ev["round"] = r
        round_history.append(ev)

        if r == 1 or r % 6 == 0 or r == rounds:
            print(
                f"  [{strategy:<7}] Round {r:02d}/{rounds} | "
                f"val_mae={ev['val_mae']:.5f} | AUC={ev['roc_auc_last_step']:.4f} | F1={ev['f1_last_step']:.4f}"
            )

    best_round = min(round_history, key=lambda d: d["val_mae"])
    final_round = round_history[-1]
    summary = {
        "strategy": strategy,
        "rounds": rounds,
        "local_epochs": local_epochs,
        "n_clients": len(clients),
        "final_val_mae": final_round["val_mae"],
        "best_val_mae": best_round["val_mae"],
        "best_round": best_round["round"],
        "final_test_normal_last_mae": final_round["test_normal_last_mae"],
        "final_test_anomaly_last_mae": final_round["test_anomaly_last_mae"],
        "final_roc_auc": final_round["roc_auc_last_step"],
        "final_f1": final_round["f1_last_step"],
        "hyperparams": (
            f"mu={mu_prox}"
            if strategy == "FedProx"
            else (f"beta={nag_beta}, lr_s={server_lr}" if strategy == "FedNAG" else "standard weighted avg")
        ),
    }
    return summary, round_history


def save_federated_charts(
    summary_df: pd.DataFrame, histories: Dict[str, List[Dict]], out_path: Path
) -> None:
    """Create 2-panel comparison figure: convergence curves + final metric bars."""
    colors = {"FedAvg": "#64748b", "FedProx": "#0f766e", "FedNAG": "#4338ca"}
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=150)

    ax = axes[0]
    for strat, hist in histories.items():
        rs = [h["round"] for h in hist]
        maes = [h["val_mae"] for h in hist]
        ax.plot(rs, maes, marker="o", markersize=3.5, lw=2.2, label=strat, color=colors[strat])
    ax.set_title("Global Validation MAE vs Federated Round (Non-IID)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Validation MAE (Lower is Better)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1]
    strats = summary_df["strategy"].tolist()
    x = np.arange(len(strats))
    width = 0.36
    b1 = ax.bar(x - width / 2, summary_df["final_roc_auc"], width, label="ROC-AUC (Last Step)", color="#0f766e")
    b2 = ax.bar(x + width / 2, summary_df["final_f1"], width, label="F1 Score (Last Step)", color="#4338ca")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(strats)
    ax.set_ylim(0, 1.05)
    ax.set_title("Anomaly Detection Performance Under Non-IID Data", fontsize=11, fontweight="bold")
    ax.set_ylabel("Score (Higher is Better)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)

    fig.suptitle("MicroFed-AD Federated Learning Simulation (4 Non-IID Edge Clients)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    print("=== MicroFed-AD Task 4: Federated Learning Simulation ===")
    data = prepare_datasets(window_size=WINDOW_SIZE, stride=1, seed=SEED, save_norm=False)
    clients = create_non_iid_clients(data["X_train"], data["train_types"], n_clients=4)
    print("Non-IID Client Partitions:")
    for c in clients:
        print(f"  - {c['name']}: {c['n_samples']} normal windows (mean norm air temp={c['mean_air_temp_norm']:.3f})")

    summaries = []
    histories: Dict[str, List[Dict]] = {}
    for strat in ["FedAvg", "FedProx", "FedNAG"]:
        print(f"\nRunning {strat} ...")
        s, h = run_federated_strategy(
            strat,
            clients,
            data["X_val"],
            data["X_test"],
            data["y_test"],
            rounds=18,
            local_epochs=2,
            batch_size=64,
            lr=3e-3,
            mu_prox=0.05,
            nag_beta=0.6,
            server_lr=1.0,
            seed=SEED,
        )
        summaries.append(s)
        histories[strat] = h

    df = pd.DataFrame(summaries)
    csv_path = REPORTS_DIR / "federated_comparison.csv"
    df.to_csv(csv_path, index=False)

    rounds_payload = {
        "n_clients": len(clients),
        "clients": [
            {"name": c["name"], "n_samples": c["n_samples"], "mean_air_temp_norm": c["mean_air_temp_norm"]}
            for c in clients
        ],
        "strategies": summaries,
        "histories": histories,
        "conclusion": "FedProx/FedNAG typically outperform FedAvg under non-IID client distributions by reducing client drift (FedProx) or accelerating server-side momentum convergence (FedNAG).",
    }
    rounds_path = REPORTS_DIR / "federated_rounds.json"
    with open(rounds_path, "w", encoding="utf-8") as f:
        json.dump(rounds_payload, f, indent=2)

    chart_path = REPORTS_DIR / "federated_comparison.png"
    save_federated_charts(df, histories, chart_path)

    print("\n=== Federated Summary ===")
    print(df[["strategy", "final_val_mae", "best_val_mae", "final_roc_auc", "final_f1"]].to_string(index=False))
    print(f"\nSaved: {csv_path}")
    print(f"Saved: {rounds_path}")
    print(f"Saved: {chart_path}")


if __name__ == "__main__":
    main()
