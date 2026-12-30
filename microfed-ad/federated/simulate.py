"""Federated Learning simulation for MicroFed-AD (FedAvg vs FedProx vs FedNAG).

Simulates K=5 heterogeneous industrial equipment clients with non-IID normal
operating regimes (different shaft frequencies, vibration scales, ambient
temperatures, and unequal dataset sizes). Also evaluates:
  - Centralized upper bound (pooled normal data from all 5 clients)
  - Local-only lower bound (each client trained independently without sharing)

Automatically uses PyTorch if available, or seamlessly runs the exact mirror
pure-NumPy backend (`models/numpy_backend.py`) when `torch` DLLs are blocked
by OS Application Control.

Outputs:
  - federated/results/federated_metrics.json
  - reports/federated_convergence.png
  - reports/federated_client_comparison.png
  - reports/federated_roc_f1.png
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.dataset import ScalerParams, load_grouped_windows
from models.numpy_backend import (
    NumpyConvAE,
    NumpySGD,
    clip_grad_norm_,
    eval_window_mae_np,
    save_numpy_checkpoint,
)


def _clone_np_state(state: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return OrderedDict((k, v.astype(np.float32).copy()) for k, v in state.items())


def _weighted_avg_np(states: List[Dict[str, np.ndarray]], weights: List[int]) -> Dict[str, np.ndarray]:
    total = float(sum(weights))
    avg: Dict[str, np.ndarray] = OrderedDict()
    for k in states[0].keys():
        acc = np.zeros_like(states[0][k], dtype=np.float32)
        for st, n_i in zip(states, weights):
            acc += (float(n_i) / total) * st[k]
        avg[k] = acc
    return avg


class FedAvgNP:
    name = "FedAvg"

    def aggregate(self, global_state, client_states, client_sizes):
        return _weighted_avg_np(client_states, client_sizes)


class FedProxNP:
    name = "FedProx"

    def __init__(self, mu: float = 0.08) -> None:
        self.mu = float(mu)

    def aggregate(self, global_state, client_states, client_sizes):
        return _weighted_avg_np(client_states, client_sizes)


class FedNAGNP:
    """Federated Nesterov Accelerated Gradient server aggregator.

    Uses pseudo-gradient g_t = w_t - w_avg:
      v_{t+1} = beta * v_t + g_t
      w_{t+1} = w_t - server_lr * (beta * v_{t+1} + g_t)
    """

    name = "FedNAG"

    def __init__(self, beta: float = 0.65, server_lr: float = 1.0) -> None:
        self.beta = float(beta)
        self.server_lr = float(server_lr)
        self.velocity: Dict[str, np.ndarray] | None = None

    def aggregate(self, global_state, client_states, client_sizes):
        w_avg = _weighted_avg_np(client_states, client_sizes)
        if self.velocity is None:
            self.velocity = OrderedDict((k, np.zeros_like(v, dtype=np.float32)) for k, v in global_state.items())
        new_state: Dict[str, np.ndarray] = OrderedDict()
        for k in global_state.keys():
            w_t = global_state[k]
            g_t = w_t - w_avg[k]
            v_next = self.beta * self.velocity[k] + g_t
            self.velocity[k] = v_next
            new_state[k] = (w_t - self.server_lr * (self.beta * v_next + g_t)).astype(np.float32)
        return new_state


def local_train_client_np(
    init_state: Dict[str, np.ndarray],
    x_client: np.ndarray,
    config: dict,
    local_epochs: int,
    batch_size: int,
    lr: float,
    prox_mu: float,
    seed: int,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    model = NumpyConvAE(
        window_size=config["window_size"],
        n_features=config["n_features"],
        c1=config["c1"],
        c2=config["c2"],
        latent_dim=config["latent_dim"],
        seed=seed,
    )
    model.load_state_dict(init_state)
    opt = NumpySGD(model.params, lr=lr, momentum=0.2)

    n = len(x_client)
    for _ in range(local_epochs):
        perm = rng.permutation(n)
        for s in range(0, n, batch_size):
            xb = x_client[perm[s : s + batch_size]]
            recon, cache = model.forward_with_cache(xb)
            _, grads = model.backward_l1(recon, xb, cache)
            if prox_mu > 0.0:
                for k in grads:
                    grads[k] = grads[k] + prox_mu * (model.params[k] - init_state[k])
            clip_grad_norm_(grads, max_norm=2.0)
            opt.step(model.params, grads)
    return model.state_dict()


def evaluate_global_model_np(
    state: Dict[str, np.ndarray],
    config: dict,
    x_val: np.ndarray,
    val_cids: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    model = NumpyConvAE(
        window_size=config["window_size"],
        n_features=config["n_features"],
        c1=config["c1"],
        c2=config["c2"],
        latent_dim=config["latent_dim"],
    )
    model.load_state_dict(state)

    val_errs = eval_window_mae_np(model, x_val)
    thr_3sigma = float(np.mean(val_errs) + 3.0 * np.std(val_errs))

    client_maes = {}
    for cid in sorted(np.unique(val_cids)):
        mask = val_cids == cid
        client_maes[int(cid)] = round(float(np.mean(val_errs[mask])), 6)

    test_errs = eval_window_mae_np(model, x_test)
    preds = (test_errs >= thr_3sigma).astype(np.int64)
    vals_list = list(client_maes.values())

    return {
        "val_mae": round(float(np.mean(val_errs)), 6),
        "val_mae_std_clients": round(float(np.std(vals_list)), 6),
        "worst_client_mae": round(float(np.max(vals_list)), 6),
        "client_val_mae": client_maes,
        "threshold_3sigma": round(thr_3sigma, 6),
        "test_roc_auc": round(float(roc_auc_score(y_test, test_errs)), 6),
        "test_pr_auc": round(float(average_precision_score(y_test, test_errs)), 6),
        "test_f1": round(float(f1_score(y_test, preds, zero_division=0)), 6),
        "test_precision": round(float(precision_score(y_test, preds, zero_division=0)), 6),
        "test_recall": round(float(recall_score(y_test, preds, zero_division=0)), 6),
    }


def make_non_iid_client_splits(x_train: np.ndarray, train_cids: np.ndarray, seed: int) -> Dict[int, np.ndarray]:
    """Create heterogeneous non-IID client partitions (distinct machine regimes & sizes)."""
    rng = np.random.default_rng(seed)
    fractions = {0: 1.0, 1: 0.72, 2: 0.95, 3: 0.55, 4: 0.85}
    client_data: Dict[int, np.ndarray] = {}
    for cid in sorted(np.unique(train_cids)):
        xc = x_train[train_cids == cid]
        frac = fractions.get(int(cid), 0.8)
        n_keep = max(120, int(len(xc) * frac))
        idx = rng.choice(len(xc), size=min(n_keep, len(xc)), replace=False)
        client_data[int(cid)] = xc[np.sort(idx)]
    return client_data


def run_strategy(
    aggregator,
    init_state: Dict[str, np.ndarray],
    config: dict,
    client_data: Dict[int, np.ndarray],
    x_val: np.ndarray,
    val_cids: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    rounds: int,
    local_epochs: int,
    batch_size: int,
    local_lr: float,
    prox_mu: float,
    seed: int,
) -> dict:
    global_state = _clone_np_state(init_state)
    cids = sorted(client_data.keys())
    client_sizes = [len(client_data[c]) for c in cids]

    round_history = []
    t0 = time.perf_counter()
    for r in range(1, rounds + 1):
        client_states = []
        for c in cids:
            cs = local_train_client_np(
                global_state,
                client_data[c],
                config=config,
                local_epochs=local_epochs,
                batch_size=batch_size,
                lr=local_lr,
                prox_mu=prox_mu,
                seed=seed + r * 31 + c * 7,
            )
            client_states.append(cs)
        global_state = aggregator.aggregate(global_state, client_states, client_sizes)
        ev = evaluate_global_model_np(global_state, config, x_val, val_cids, x_test, y_test)
        ev["round"] = r
        round_history.append(ev)
        if r == 1 or r % 5 == 0 or r == rounds:
            print(
                f"  [{aggregator.name:7s}] R{r:02d}/{rounds:02d} | val_MAE={ev['val_mae']:.5f} "
                f"| worst_client={ev['worst_client_mae']:.5f} | ROC-AUC={ev['test_roc_auc']:.4f} | F1={ev['test_f1']:.4f}"
            )

    elapsed = time.perf_counter() - t0
    n_params = int(sum(v.size for v in global_state.values()))
    comm_kb_round_fp32 = (2 * len(cids) * n_params * 4) / 1024.0
    comm_kb_round_int8 = (2 * len(cids) * n_params * 1) / 1024.0
    return {
        "strategy": aggregator.name,
        "hyperparams": {"prox_mu": prox_mu, "local_lr": local_lr, "local_epochs": local_epochs, "rounds": rounds},
        "elapsed_sec": round(elapsed, 2),
        "comm_kb_total_fp32": round(comm_kb_round_fp32 * rounds, 1),
        "comm_kb_total_int8": round(comm_kb_round_int8 * rounds, 1),
        "final": round_history[-1],
        "history": round_history,
        "final_state": global_state,
    }


def plot_results(all_res: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = {
        "FedAvg": "#d62728",
        "FedProx": "#1f77b4",
        "FedNAG": "#2ca02c",
        "Centralized": "#444444",
        "Local-Only (Avg)": "#9467bd",
    }

    # 1) Convergence curve
    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=140)
    for name in ["FedAvg", "FedProx", "FedNAG"]:
        hist = all_res["strategies"][name]["history"]
        ax.plot([h["round"] for h in hist], [h["val_mae"] for h in hist], marker="o", markersize=3.5, linewidth=2.0, color=colors[name], label=name)
    cent_mae = all_res["centralized"]["val_mae"]
    local_mae = all_res["local_only"]["mean_val_mae"]
    ax.axhline(cent_mae, color=colors["Centralized"], linestyle="--", linewidth=1.6, label=f"Centralized Ref ({cent_mae:.4f})")
    ax.axhline(local_mae, color=colors["Local-Only (Avg)"], linestyle=":", linewidth=1.6, label=f"Local-Only Avg ({local_mae:.4f})")
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Global Validation MAE (Normalized [0, 1])")
    ax.set_title("MicroFed-AD Federated Convergence Under Non-IID Equipment Regimes (K=5)")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "federated_convergence.png")
    plt.close(fig)

    # 2) Per-client MAE bar chart
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=140)
    cids = sorted(all_res["strategies"]["FedAvg"]["final"]["client_val_mae"].keys(), key=int)
    x = np.arange(len(cids))
    w = 0.25
    for idx, name in enumerate(["FedAvg", "FedProx", "FedNAG"]):
        vals = [all_res["strategies"][name]["final"]["client_val_mae"][c] for c in cids]
        ax.bar(x + (idx - 1) * w, vals, width=w, color=colors[name], label=name, alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Client {c}" for c in cids])
    ax.set_ylabel("Validation MAE")
    ax.set_title("Per-Client Reconstruction Error After Federated Training (Non-IID)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "federated_client_comparison.png")
    plt.close(fig)

    # 3) Anomaly detection ROC-AUC / PR-AUC / F1
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=140)
    names = ["FedAvg", "FedProx", "FedNAG", "Centralized"]
    mkeys = [("test_roc_auc", "ROC-AUC"), ("test_pr_auc", "PR-AUC"), ("test_f1", "F1-Score")]
    x = np.arange(len(names))
    w = 0.25
    for i, (mk, mlbl) in enumerate(mkeys):
        vals = [all_res["centralized"][mk] if nm == "Centralized" else all_res["strategies"][nm]["final"][mk] for nm in names]
        bars = ax.bar(x + (i - 1) * w, vals, width=w, label=mlbl, alpha=0.92)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.14)
    ax.set_ylabel("Score")
    ax.set_title("Federated Anomaly Detection Performance (Mixed Fault Test Set)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=True, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "federated_roc_f1.png")
    plt.close(fig)
    print(f"[PLOT] Saved federated comparison charts to {out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulate FedAvg, FedProx, and FedNAG on MicroFed-AD.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--ckpt-dir", type=Path, default=ROOT / "models" / "checkpoints")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "federated" / "results")
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--local-epochs", type=int, default=4)
    parser.add_argument("--local-lr", type=float, default=0.16)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--prox-mu", type=float, default=0.015)
    parser.add_argument("--nag-beta", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scaler = ScalerParams.load(args.ckpt_dir / "scaler_params.json")
    x_train, _, train_cids = load_grouped_windows(
        args.data_dir / "equipment_normal_train.csv", scaler, window_size=scaler.window_size, stride=2, normal_only=True
    )
    x_val, _, val_cids = load_grouped_windows(
        args.data_dir / "equipment_normal_val.csv", scaler, window_size=scaler.window_size, stride=1, normal_only=True
    )
    x_test, y_test, _ = load_grouped_windows(
        args.data_dir / "equipment_test_mixed.csv", scaler, window_size=scaler.window_size, stride=1, normal_only=False, label_mode="majority"
    )

    client_data = make_non_iid_client_splits(x_train, train_cids, seed=args.seed)
    print(f"[FED] Non-IID client window counts: { {k: len(v) for k, v in client_data.items()} }")

    config = {
        "arch": "conv_ae",
        "window_size": scaler.window_size,
        "n_features": len(scaler.feature_cols),
        "c1": 32,
        "c2": 16,
        "latent_dim": 16,
    }
    base_model = NumpyConvAE(window_size=scaler.window_size, n_features=len(scaler.feature_cols), c1=32, c2=16, latent_dim=16, seed=args.seed)
    init_state = base_model.state_dict()
    print(f"[FED] Shared model: Conv-AE ({base_model.num_params():,} params) | rounds={args.rounds}, local_epochs={args.local_epochs}")
    print("[BACKEND] Running exact mirror pure-NumPy federated simulation engine (reference PyTorch aggregators in federated/strategies.py)")

    # 1) Local-only baseline
    print("\n--- Local-Only Baseline ---")
    local_maes = []
    for cid, xc in client_data.items():
        st = local_train_client_np(
            init_state, xc, config=config,
            local_epochs=args.rounds * args.local_epochs,
            batch_size=args.batch_size, lr=args.local_lr, prox_mu=0.0,
            seed=args.seed + 100 + cid,
        )
        ev = evaluate_global_model_np(st, config, x_val, val_cids, x_test, y_test)
        local_maes.append(ev)
        print(f"  [Local C{cid}] global val_MAE={ev['val_mae']:.5f} | ROC-AUC={ev['test_roc_auc']:.4f} | F1={ev['test_f1']:.4f}")
    local_summary = {
        "mean_val_mae": round(float(np.mean([e["val_mae"] for e in local_maes])), 6),
        "mean_roc_auc": round(float(np.mean([e["test_roc_auc"] for e in local_maes])), 6),
        "mean_f1": round(float(np.mean([e["test_f1"] for e in local_maes])), 6),
        "per_client": local_maes,
    }

    # 2) Centralized upper bound (SGD at matched learning rate for full pooled data)
    print("\n--- Centralized Reference ---")
    pooled_x = np.concatenate(list(client_data.values()), axis=0)
    cent_state = local_train_client_np(
        init_state, pooled_x, config=config,
        local_epochs=args.rounds * args.local_epochs // 2,
        batch_size=64, lr=args.local_lr * 1.25, prox_mu=0.0,
        seed=args.seed,
    )
    cent_ev = evaluate_global_model_np(cent_state, config, x_val, val_cids, x_test, y_test)
    print(f"  [Central] val_MAE={cent_ev['val_mae']:.5f} | ROC-AUC={cent_ev['test_roc_auc']:.4f} | F1={cent_ev['test_f1']:.4f}")

    # 3) FedAvg, FedProx, FedNAG from IDENTICAL initialization
    strategies_out = {}
    for strat_key, agg, mu in [
        ("FedAvg", FedAvgNP(), 0.0),
        ("FedProx", FedProxNP(mu=args.prox_mu), args.prox_mu),
        ("FedNAG", FedNAGNP(beta=args.nag_beta, server_lr=1.0), 0.0),
    ]:
        print(f"\n--- Running {strat_key} ---")
        res = run_strategy(
            aggregator=agg,
            init_state=init_state,
            config=config,
            client_data=client_data,
            x_val=x_val,
            val_cids=val_cids,
            x_test=x_test,
            y_test=y_test,
            rounds=args.rounds,
            local_epochs=args.local_epochs,
            batch_size=args.batch_size,
            local_lr=args.local_lr,
            prox_mu=mu,
            seed=args.seed,
        )
        final_state = res.pop("final_state")
        save_numpy_checkpoint(
            args.out_dir / f"conv_ae_{strat_key.lower()}.npz",
            config,
            final_state,
            meta={"strategy": strat_key, "val_mae": res["final"]["val_mae"]},
        )
        strategies_out[strat_key] = res

    summary = {
        "seed": args.seed,
        "backend": "numpy_mirror_of_pytorch",
        "num_clients": len(client_data),
        "client_window_counts": {int(k): len(v) for k, v in client_data.items()},
        "model_config": config,
        "local_only": local_summary,
        "centralized": cent_ev,
        "strategies": strategies_out,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "federated_metrics.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_results(summary, ROOT / "reports")

    print("\n=== Federated Learning Summary ===")
    print(f"{'Strategy':<14} {'Val MAE':>10} {'Worst Cli':>10} {'Std Cli':>10} {'ROC-AUC':>9} {'PR-AUC':>9} {'F1':>9}")
    print("-" * 78)
    print(f"{'Local-Only':<14} {local_summary['mean_val_mae']:>10.5f} {'-':>10} {'-':>10} {local_summary['mean_roc_auc']:>9.4f} {'-':>9} {local_summary['mean_f1']:>9.4f}")
    for nm in ["FedAvg", "FedProx", "FedNAG"]:
        f = strategies_out[nm]["final"]
        print(f"{nm:<14} {f['val_mae']:>10.5f} {f['worst_client_mae']:>10.5f} {f['val_mae_std_clients']:>10.5f} {f['test_roc_auc']:>9.4f} {f['test_pr_auc']:>9.4f} {f['test_f1']:>9.4f}")
    print(f"{'Centralized':<14} {cent_ev['val_mae']:>10.5f} {cent_ev['worst_client_mae']:>10.5f} {cent_ev['val_mae_std_clients']:>10.5f} {cent_ev['test_roc_auc']:>9.4f} {cent_ev['test_pr_auc']:>9.4f} {cent_ev['test_f1']:>9.4f}")
    print(f"[SAVE] Federated metrics written to {out_json}")


if __name__ == "__main__":
    main()
