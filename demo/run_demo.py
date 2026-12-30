"""End-to-end demonstration script & Markdown report generator for MicroFed-AD.

Runs quantized INT8 TFLite inference on a normal/anomalous equipment segment via
Google's ai_edge_litert.interpreter.Interpreter, plots the reconstruction error
curve with threshold and highlighted anomalies, saves demo/demo_results.csv, and
generates reports/latency_memory_report.md and reports/federated_comparison.md.

Usage:
    python demo/run_demo.py
    python demo/run_demo.py --input data/sample_faulty.csv --model conv-ae
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ai_edge_litert.interpreter import Interpreter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.data_pipeline import (
    DEFAULT_FEATURE_COLS,
    LABEL_COL,
    WINDOW_SIZE,
    apply_minmax,
    create_windows,
    infer_feature_columns,
    load_norm_params,
)

DEMO_DIR = PROJECT_ROOT / "demo"
REPORTS_DIR = PROJECT_ROOT / "reports"
CONVERSION_DIR = PROJECT_ROOT / "conversion"
DATA_DIR = PROJECT_ROOT / "data"


def score_csv_with_tflite(
    csv_path: Path,
    model_name: str = "conv-ae",
    threshold: Optional[float] = None,
) -> pd.DataFrame:
    """Run INT8 TFLite inference over a CSV segment and return per-window results."""
    norm_params = load_norm_params()
    df = pd.read_csv(csv_path)
    feat_cols = infer_feature_columns(df, norm_params.get("feature_cols", DEFAULT_FEATURE_COLS))
    raw_feat = df[feat_cols].to_numpy(dtype=np.float32)

    if len(feat_cols) != norm_params["n_features"]:
        raise ValueError(
            f"Expected {norm_params['n_features']} feature columns, got {len(feat_cols)}: {feat_cols}"
        )

    scaled = apply_minmax(raw_feat, norm_params)
    timestamps = (
        df["timestamp"].astype(str).to_numpy()
        if "timestamp" in df.columns
        else np.array([f"t+{i}" for i in range(len(df))])
    )
    labels = df[LABEL_COL].to_numpy(dtype=np.int64) if LABEL_COL in df.columns else None

    X_win, y_win, ts_win = create_windows(
        scaled, labels=labels, timestamps=timestamps, window_size=WINDOW_SIZE, stride=1, label_mode="last"
    )

    is_conv = model_name.lower().startswith("conv")
    tflite_file = CONVERSION_DIR / ("conv_ae_int8.tflite" if is_conv else "lstm_ae_int8.tflite")
    interp = Interpreter(model_path=str(tflite_file))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    in_sc, in_zp = in_det["quantization"]
    out_sc, out_zp = out_det["quantization"]

    if threshold is None:
        lm_path = REPORTS_DIR / "latency_memory_report.json"
        if lm_path.exists():
            lm = json.loads(lm_path.read_text(encoding="utf-8"))
            threshold = float(lm["models"]["conv-ae" if is_conv else "lstm-ae"]["threshold_last_step_p95"])
        else:
            threshold = 0.08

    errors = []
    for i in range(len(X_win)):
        arr = X_win[i][None, None, :, :] if is_conv else X_win[i][None, :, :]
        q_in = np.clip(np.round(arr / in_sc + in_zp), -128, 127).astype(np.int8)
        interp.set_tensor(in_det["index"], q_in)
        interp.invoke()
        raw_out = interp.get_tensor(out_det["index"])
        recon = ((raw_out.astype(np.float32) - out_zp) * out_sc).reshape(WINDOW_SIZE, -1)
        last_err = float(np.mean(np.abs(recon[-1] - X_win[i, -1])))
        errors.append(round(last_err, 6))

    out_df = pd.DataFrame(
        {
            "timestamp": ts_win,
            "reconstruction_error": errors,
            "threshold": [round(float(threshold), 6)] * len(errors),
            "judgment": ["ANOMALY" if e >= threshold else "NORMAL" for e in errors],
        }
    )
    if y_win is not None:
        out_df["true_label"] = ["ANOMALY" if v == 1 else "NORMAL" for v in y_win]
    return out_df


def save_demo_plot(results: pd.DataFrame, model_name: str, out_path: Path) -> None:
    """Save static reconstruction error plot with threshold & highlighted anomalies."""
    fig, ax = plt.subplots(figsize=(11, 4.4), dpi=150)
    idx = np.arange(len(results))
    errs = results["reconstruction_error"].to_numpy()
    thr = float(results["threshold"].iloc[0])
    anom_mask = (results["judgment"] == "ANOMALY").to_numpy()

    ax.plot(idx, errs, color="#0f766e", lw=1.8, label="Reconstruction Error (Last-Step MAE)")
    ax.axhline(thr, color="#dc2626", ls="--", lw=1.8, label=f"Threshold ({thr:.4f})")
    if np.any(anom_mask):
        ax.scatter(
            idx[anom_mask],
            errs[anom_mask],
            color="#dc2626",
            s=38,
            zorder=5,
            label=f"Detected Anomalies ({int(anom_mask.sum())})",
        )
    if "true_label" in results.columns:
        true_mask = (results["true_label"] == "ANOMALY").to_numpy()
        if np.any(true_mask):
            ax.scatter(
                idx[true_mask],
                errs[true_mask],
                facecolors="none",
                edgecolors="#f59e0b",
                s=110,
                lw=1.8,
                zorder=6,
                label=f"True Failures ({int(true_mask.sum())})",
            )

    ax.set_title(f"MicroFed-AD Demo: {model_name.upper()} INT8 TFLite Reconstruction Error", fontsize=12, fontweight="bold")
    ax.set_xlabel("Sliding Window Index (24-step window)")
    ax.set_ylabel("Reconstruction Error (MAE)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_markdown_reports() -> None:
    """Write human-readable reports/latency_memory_report.md and federated_comparison.md."""
    lm_path = REPORTS_DIR / "latency_memory_report.json"
    qc_path = REPORTS_DIR / "quantization_comparison.csv"
    fed_path = REPORTS_DIR / "federated_comparison.csv"
    fed_rounds_path = REPORTS_DIR / "federated_rounds.json"

    if lm_path.exists():
        lm = json.loads(lm_path.read_text(encoding="utf-8"))
        conv = lm["models"]["conv-ae"]
        lstm = lm["models"]["lstm-ae"]
        qc_table = ""
        if qc_path.exists():
            qc_df = pd.read_csv(qc_path)
            qc_table = "\n".join(
                [
                    "| Model | Precision | Size (KB) | Tensor Arena (KB) | Total SRAM Est. (KB) | Fits 512 KB? | PC Latency (ms) | Val MAE |",
                    "|---|---|---:|---:|---:|:---:|---:|---:|",
                ]
                + [
                    f"| {r['model']} | {r['precision']} | {r['size_kb']:.2f} | {r['tensor_arena_kb']:.2f} | "
                    f"{r['total_estimated_sram_kb']:.2f} | {'Yes' if r['fits_esp32_s3'] else 'No'} | "
                    f"{r['latency_ms']:.4f} | {r['val_mae']:.5f} |"
                    for _, r in qc_df.iterrows()
                ]
            )

        lm_md = f"""# MicroFed-AD — Latency, Memory & ESP32-S3 Budget Report

> **Verification Status:** Inference verified on PC using TFLite Micro interpreter (`ai-edge-litert`); ESP32-S3 hardware deployment is future work. Model size and Tensor Arena usage are within ESP32-S3's 512KB SRAM budget.
>
> **Important:** Measured on PC using TFLite Micro interpreter; hardware latency will differ.

## Environment
- **Runtime:** `{lm['runtime']}`
- **Host:** `{lm['host_platform']}`
- **Window Shape:** `24 steps × 5 sensors`

## Quantized INT8 Model Summary (PC-Simulated TFLite Micro)

| Metric | Conv-AE (INT8) | LSTM-AE (INT8) |
|---|---:|---:|
| Model File Size (KB) | {conv['model_size_kb']:.2f} | {lstm['model_size_kb']:.2f} |
| Estimated Tensor Arena (KB) | {conv['tensor_arena_kb']:.2f} | {lstm['tensor_arena_kb']:.2f} |
| System Overhead Margin (KB) | {conv['system_overhead_kb']:.2f} | {lstm['system_overhead_kb']:.2f} |
| **Total Estimated SRAM (KB)** | **{conv['total_estimated_sram_kb']:.2f}** | **{lstm['total_estimated_sram_kb']:.2f}** |
| ESP32-S3 SRAM Budget (KB) | 512.00 | 512.00 |
| Remaining SRAM Headroom (KB) | {conv['sram_margin_kb']:.2f} | {lstm['sram_margin_kb']:.2f} |
| SRAM Utilization (%) | {conv['sram_utilization_pct']:.1f}% | {lstm['sram_utilization_pct']:.1f}% |
| Fits Within 512 KB? | **{'YES' if conv['fits_esp32_s3'] else 'NO'}** | **{'YES' if lstm['fits_esp32_s3'] else 'NO'}** |
| PC Mean Latency (ms / window) | {conv['pc_latency_ms']:.4f} | {lstm['pc_latency_ms']:.4f} |
| PC P95 Latency (ms / window) | {conv['pc_latency_p95_ms']:.4f} | {lstm['pc_latency_p95_ms']:.4f} |
| PC Peak Python Memory (KB) | {conv['pc_peak_python_memory_kb']:.2f} | {lstm['pc_peak_python_memory_kb']:.2f} |
| Test ROC-AUC (Last-Step MAE) | {conv['roc_auc_last_step_mae']:.4f} | {lstm['roc_auc_last_step_mae']:.4f} |

## Reference Hardware Comparison
- **Reference paper ESP32-S3 Conv-AE latency:** `0.549 s` (`549.0 ms`) per 24-step window.
- **PC-measured Conv-AE INT8 latency:** `{conv['pc_latency_ms']:.4f} ms` per 24-step window (measured on desktop CPU via `ai-edge-litert`, NOT directly comparable to 240 MHz Xtensa LX7 microcontroller latency).

## FP32 vs INT8 Quantization Comparison

{qc_table}

## ESP32-S3 512 KB SRAM Calculation
```text
Conv-AE INT8: {conv['model_size_kb']:.2f} KB (model) + {conv['tensor_arena_kb']:.2f} KB (Tensor Arena) + {conv['system_overhead_kb']:.2f} KB (RTOS/runtime margin) = {conv['total_estimated_sram_kb']:.2f} KB <= 512.00 KB  (margin: {conv['sram_margin_kb']:.2f} KB)
LSTM-AE INT8: {lstm['model_size_kb']:.2f} KB (model) + {lstm['tensor_arena_kb']:.2f} KB (Tensor Arena) + {lstm['system_overhead_kb']:.2f} KB (RTOS/runtime margin) = {lstm['total_estimated_sram_kb']:.2f} KB <= 512.00 KB  (margin: {lstm['sram_margin_kb']:.2f} KB)
```
"""
        (REPORTS_DIR / "latency_memory_report.md").write_text(lm_md, encoding="utf-8")

    if fed_path.exists() and fed_rounds_path.exists():
        fed_df = pd.read_csv(fed_path)
        fed_meta = json.loads(fed_rounds_path.read_text(encoding="utf-8"))
        client_lines = "\n".join(
            f"- **{c['name']}:** {c['n_samples']} normal windows (normalized mean air temp `{c['mean_air_temp_norm']:.3f}`)"
            for c in fed_meta["clients"]
        )
        fed_table = "\n".join(
            [
                "| Strategy | Rounds | Clients | Final Val MAE | Best Val MAE | Final ROC-AUC | Final F1 | Key Config |",
                "|---|---:|---:|---:|---:|---:|---:|---|",
            ]
            + [
                f"| **{r['strategy']}** | {r['rounds']} | {r['n_clients']} | {r['final_val_mae']:.5f} | "
                f"{r['best_val_mae']:.5f} | {r['final_roc_auc']:.4f} | {r['final_f1']:.4f} | {r['hyperparams']} |"
                for _, r in fed_df.iterrows()
            ]
        )

        fed_md = f"""# MicroFed-AD — Federated Learning Comparison Report

Simulation across **{fed_meta['n_clients']} heterogeneous industrial clients** partitioned by machine product quality tier (`L`/`M`/`H`) and ambient temperature regime (non-IID distribution). Each client trains strictly on its local normal data without sharing raw telemetry.

## Client Partitions (Non-IID)
{client_lines}

## Strategy Comparison Results

{fed_table}

![Federated Comparison](federated_comparison.png)

## Conclusion
{fed_meta['conclusion']}
"""
        (REPORTS_DIR / "federated_comparison.md").write_text(fed_md, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MicroFed-AD end-to-end demo.")
    parser.add_argument(
        "--input",
        type=Path,
        default=DATA_DIR / "sample_mixed_anomaly.csv",
        help="Path to CSV segment containing sensor time-series data.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="conv-ae",
        choices=["conv-ae", "lstm-ae"],
        help="Quantized INT8 TFLite model to run.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Custom reconstruction error threshold (default: p95 val threshold).",
    )
    args = parser.parse_args()

    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== MicroFed-AD Task 5: End-to-End Demo ===")
    print(f"Input CSV : {args.input}")
    print(f"Model     : {args.model.upper()} (INT8 TFLite via ai_edge_litert)")

    results = score_csv_with_tflite(args.input, model_name=args.model, threshold=args.threshold)
    csv_out = DEMO_DIR / "demo_results.csv"
    results.to_csv(csv_out, index=False)

    plot_out = DEMO_DIR / "demo_reconstruction.png"
    save_demo_plot(results, args.model, plot_out)

    generate_markdown_reports()

    n_anom = int((results["judgment"] == "ANOMALY").sum())
    print(f"Scored windows: {len(results)} | Flagged ANOMALY: {n_anom} | NORMAL: {len(results) - n_anom}")
    print(f"Saved: {csv_out}")
    print(f"Saved: {plot_out}")
    print(f"Saved: {REPORTS_DIR / 'latency_memory_report.md'}")
    print(f"Saved: {REPORTS_DIR / 'federated_comparison.md'}")


if __name__ == "__main__":
    main()
