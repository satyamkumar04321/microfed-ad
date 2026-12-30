"""End-to-end demonstration script for MicroFed-AD."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from conversion.convert import _get_tflite_interpreter
from data.dataset import ScalerParams


def _shade_regions(ax, x, mask, color, alpha, label=None):
    used = False
    in_seg = False
    s = 0
    for i, m in enumerate(mask):
        if m == 1 and not in_seg:
            in_seg = True
            s = i
        elif m == 0 and in_seg:
            in_seg = False
            ax.axvspan(x[s], x[i], color=color, alpha=alpha, label=(label if not used else None))
            used = True
    if in_seg:
        ax.axvspan(x[s], x[-1], color=color, alpha=alpha, label=(label if not used else None))


def run_demo(stream_csv: Path, model_path: Path, scaler_path: Path, metrics_path: Path, out_plot: Path, out_json: Path) -> dict:
    scaler = ScalerParams.load(scaler_path)
    conv_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    threshold = float(conv_metrics["conv_ae"]["int8"]["eval"]["threshold_3sigma"])

    model_bytes = model_path.read_bytes()
    interp = _get_tflite_interpreter(model_bytes)
    interp.allocate_tensors()
    in_det, out_det = interp.get_input_details()[0], interp.get_output_details()[0]
    in_scale, in_zp = in_det["quantization"]
    out_scale, out_zp = out_det["quantization"]

    df = pd.read_csv(stream_csv)
    raw = df[scaler.feature_cols].to_numpy(dtype=np.float32)
    timestamps = df["timestamp"].to_numpy() if "timestamp" in df.columns else np.arange(len(df))
    labels = df["label"].to_numpy(dtype=np.int64) if "label" in df.columns else np.zeros(len(df), dtype=np.int64)

    scaled = scaler.transform(raw)
    w = scaler.window_size

    window_times, window_maes, window_gt, window_pred, window_lat_ms = [], [], [], [], []
    for end in range(w, len(scaled) + 1):
        win = scaled[end - w : end]
        inp = (np.clip(np.round(win / in_scale + in_zp), -128, 127).astype(np.int8) if in_det["dtype"] == np.int8 else win.astype(in_det["dtype"]))[None, :, :]
        t0 = time.perf_counter_ns()
        interp.set_tensor(in_det["index"], inp)
        interp.invoke()
        t1 = time.perf_counter_ns()
        out_raw = interp.get_tensor(out_det["index"])[0]
        recon = (out_raw.astype(np.float32) - out_zp) * out_scale if out_det["dtype"] == np.int8 else out_raw.astype(np.float32)
        mae = float(np.mean(np.abs(recon - win)))
        window_times.append(float(timestamps[end - 1]))
        window_maes.append(mae)
        window_gt.append(1 if np.mean(labels[end - w : end] > 0) >= 0.5 else 0)
        window_pred.append(1 if mae >= threshold else 0)
        window_lat_ms.append((t1 - t0) / 1e6)

    maes, gts, preds = np.asarray(window_maes), np.asarray(window_gt), np.asarray(window_pred)
    lats, wt = np.asarray(window_lat_ms), np.asarray(window_times)
    acc = float(accuracy_score(gts, preds))
    prec = float(precision_score(gts, preds, zero_division=0))
    rec = float(recall_score(gts, preds, zero_division=0))
    f1 = float(f1_score(gts, preds, zero_division=0))

    episodes, in_ep, start_t, peak_mae = [], False, None, 0.0
    for ti, pr, mv in zip(wt, preds, maes):
        if pr == 1 and not in_ep:
            in_ep, start_t, peak_mae = True, float(ti), float(mv)
        elif pr == 1 and in_ep:
            peak_mae = max(peak_mae, float(mv))
        elif pr == 0 and in_ep:
            in_ep = False
            episodes.append({"start_s": round(start_t, 2), "end_s": round(float(ti), 2), "peak_mae": round(peak_mae, 5)})
    if in_ep:
        episodes.append({"start_s": round(start_t, 2), "end_s": round(float(wt[-1]), 2), "peak_mae": round(peak_mae, 5)})

    out_plot.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.2), sharex=True, dpi=140)
    axes[0].plot(timestamps, raw[:, 0], label="vibration_x", linewidth=1.1, color="#1f77b4")
    axes[0].plot(timestamps, raw[:, 1], label="vibration_y", linewidth=1.0, color="#ff7f0e", alpha=0.8)
    _shade_regions(axes[0], timestamps, labels, color="#d62728", alpha=0.12, label="Ground-Truth Fault")
    axes[0].set_ylabel("Vibration (g)")
    axes[0].set_title("MicroFed-AD End-to-End INT8 Anomaly Detection Demo (Conv-AE)")
    axes[0].legend(loc="upper left", ncol=3, fontsize=8.5)
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(timestamps, raw[:, 2], label="temperature (°C)", linewidth=1.4, color="#9467bd")
    _shade_regions(axes[1], timestamps, labels, color="#d62728", alpha=0.12)
    axes[1].set_ylabel("Temperature (°C)")
    axes[1].legend(loc="upper left", fontsize=8.5)
    axes[1].grid(True, alpha=0.25)

    axes[2].plot(wt, maes, label="Window Reconstruction MAE (INT8)", linewidth=1.6, color="#1f77b4")
    axes[2].axhline(threshold, color="#d62728", linestyle="--", linewidth=1.6, label=f"Threshold (3-sigma = {threshold:.4f})")
    axes[2].fill_between(wt, maes, threshold, where=(maes >= threshold), color="#d62728", alpha=0.28, label="Detected Anomaly")
    _shade_regions(axes[2], timestamps, labels, color="#ff7f0e", alpha=0.10, label="Ground-Truth Fault")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Reconstruction MAE")
    axes[2].legend(loc="upper left", ncol=2, fontsize=8.5)
    axes[2].grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_plot)
    plt.close(fig)

    summary = {
        "model": model_path.name,
        "model_size_kb": round(len(model_bytes) / 1024.0, 3),
        "window_size": w,
        "total_samples": int(len(df)),
        "total_windows": int(len(maes)),
        "threshold_3sigma": round(threshold, 6),
        "normal_mae_mean": round(float(np.mean(maes[gts == 0])), 6) if np.any(gts == 0) else None,
        "anomaly_mae_mean": round(float(np.mean(maes[gts == 1])), 6) if np.any(gts == 1) else None,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "pc_latency_mean_ms": round(float(np.mean(lats)), 4),
        "pc_latency_p95_ms": round(float(np.percentile(lats, 95)), 4),
        "detected_episodes": episodes,
        "plot_path": str(out_plot.relative_to(ROOT)),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== MicroFed-AD Demo Anomaly Judgment Summary ===")
    print(f"Model             : {model_path.name} ({summary['model_size_kb']:.2f} KB, INT8)")
    print(f"Windows Evaluated : {summary['total_windows']} (window={w} steps)")
    print(f"Threshold (3-sig) : {summary['threshold_3sigma']:.5f}")
    print(f"Mean Normal MAE   : {summary['normal_mae_mean']:.5f}")
    print(f"Mean Anomaly MAE  : {summary['anomaly_mae_mean']:.5f}")
    print(f"Accuracy / F1     : {acc:.4f} / {f1:.4f}  (Precision={prec:.4f}, Recall={rec:.4f})")
    print(f"PC Mean Latency   : {summary['pc_latency_mean_ms']:.4f} ms/window (p95={summary['pc_latency_p95_ms']:.4f} ms)")
    print(f"Detected Episodes : {len(episodes)}")
    for idx, ep in enumerate(episodes, 1):
        print(f"  #{idx}: t=[{ep['start_s']:.1f}s .. {ep['end_s']:.1f}s] | peak_MAE={ep['peak_mae']:.5f}")
    print(f"[PLOT] Saved visualization to {out_plot}")
    print(f"[SAVE] Demo JSON written to {out_json}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end MicroFed-AD anomaly detection demo.")
    parser.add_argument("--stream-csv", type=Path, default=ROOT / "data" / "raw" / "equipment_demo_stream.csv")
    parser.add_argument("--model-path", type=Path, default=ROOT / "conversion" / "artifacts" / "conv_ae_int8.tflite")
    parser.add_argument("--scaler-path", type=Path, default=ROOT / "models" / "checkpoints" / "scaler_params.json")
    parser.add_argument("--metrics-path", type=Path, default=ROOT / "conversion" / "artifacts" / "conversion_metrics.json")
    parser.add_argument("--out-plot", type=Path, default=ROOT / "demo" / "demo_anomaly_detection.png")
    parser.add_argument("--out-json", type=Path, default=ROOT / "demo" / "demo_results.json")
    args = parser.parse_args()
    run_demo(args.stream_csv, args.model_path, args.scaler_path, args.metrics_path, args.out_plot, args.out_json)


if __name__ == "__main__":
    main()
