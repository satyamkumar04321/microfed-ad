"""PC-side bit-exact simulation of the ESP32-S3 TFLite Micro firmware pipeline."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from conversion.convert import _get_tflite_interpreter


def parse_header_constants(header_path: Path, prefix: str) -> dict:
    text = header_path.read_text(encoding="utf-8")

    def _grab(name: str, cast):
        m = re.search(rf"k{prefix}{name}\s*=\s*([^;]+);", text)
        if not m:
            raise ValueError(f"Could not find k{prefix}{name} in {header_path}")
        val = m.group(1).strip().rstrip("f").replace(" ", "")
        if "*" in val:
            a, b = val.split("*")
            return cast(int(a) * int(b))
        return cast(val)

    def _grab_array(name: str) -> np.ndarray:
        m = re.search(rf"k{prefix}{name}\[\d+\]\s*=\s*\{{([^}}]+)\}};", text)
        if not m:
            raise ValueError(f"Could not find k{prefix}{name} array in {header_path}")
        return np.asarray([float(v.strip().rstrip("f")) for v in m.group(1).split(",")], dtype=np.float32)

    return {
        "window_size": _grab("WindowSize", int),
        "num_features": _grab("NumFeatures", int),
        "arena_bytes": _grab("RecommendedArenaBytes", int),
        "threshold": _grab("AnomalyThreshold", float),
        "in_scale": _grab("InputScale", float),
        "in_zp": _grab("InputZeroPoint", int),
        "out_scale": _grab("OutputScale", float),
        "out_zp": _grab("OutputZeroPoint", int),
        "feat_min": _grab_array("FeatureMin"),
        "feat_max": _grab_array("FeatureMax"),
    }


def simulate_firmware(model_name: str, stream_csv: Path, max_steps: int = 720, save_json: Path | None = None) -> dict:
    prefix = "ConvAe" if model_name == "conv_ae" else "LstmAe"
    header_path = ROOT / "firmware" / "include" / f"{model_name}_model.h"
    tflite_path = ROOT / "firmware" / "data" / f"{model_name}_int8.tflite"

    cfg = parse_header_constants(header_path, prefix)
    model_bytes = tflite_path.read_bytes()
    interp = _get_tflite_interpreter(model_bytes)
    interp.allocate_tensors()
    in_det, out_det = interp.get_input_details()[0], interp.get_output_details()[0]

    df = pd.read_csv(stream_csv).head(max_steps)
    raw_data = df[["vibration_x", "vibration_y", "temperature"]].to_numpy(dtype=np.float32)
    labels = df["label"].to_numpy(dtype=np.int64) if "label" in df.columns else np.zeros(len(df), dtype=np.int64)

    w, c = cfg["window_size"], cfg["num_features"]
    ring = np.zeros((w, c), dtype=np.float32)
    write_idx = seen = 0
    span = np.maximum(cfg["feat_max"] - cfg["feat_min"], 1e-6)

    telemetry, y_true_w, y_pred_w = [], [], []
    for step in range(len(raw_data)):
        ring[write_idx] = np.clip((raw_data[step] - cfg["feat_min"]) / span, 0.0, 1.0)
        write_idx = (write_idx + 1) % w
        seen += 1
        if seen < w:
            continue

        norm_win = ring[[(write_idx + t) % w for t in range(w)]]
        if in_det["dtype"] == np.int8:
            q_in = np.clip(np.round(norm_win / cfg["in_scale"]) + cfg["in_zp"], -128, 127).astype(np.int8)
        else:
            q_in = norm_win.astype(in_det["dtype"])

        t0 = time.perf_counter_ns()
        interp.set_tensor(in_det["index"], q_in[None, :, :])
        interp.invoke()
        t1 = time.perf_counter_ns()

        out_raw = interp.get_tensor(out_det["index"])[0]
        recon = (out_raw.astype(np.float32) - cfg["out_zp"]) * cfg["out_scale"] if out_det["dtype"] == np.int8 else out_raw.astype(np.float32)
        mae = float(np.mean(np.abs(recon - norm_win)))
        pred = 1 if mae >= cfg["threshold"] else 0
        gt = 1 if np.mean(labels[max(0, step - w + 1) : step + 1] > 0) >= 0.5 else 0
        y_true_w.append(gt)
        y_pred_w.append(pred)
        telemetry.append({
            "model": model_name,
            "window_id": len(telemetry) + 1,
            "latency_ms": round((t1 - t0) / 1e6, 4),
            "mae": round(mae, 5),
            "threshold": round(cfg["threshold"], 5),
            "anomaly": pred,
            "ground_truth": gt,
        })

    lats = np.array([r["latency_ms"] for r in telemetry])
    f1 = float(f1_score(y_true_w, y_pred_w, zero_division=0))
    prec = float(precision_score(y_true_w, y_pred_w, zero_division=0))
    rec = float(recall_score(y_true_w, y_pred_w, zero_division=0))

    summary = {
        "execution_mode": "PC_SIMULATION_USING_GOOGLE_LITERT",
        "model": model_name,
        "header_verified": str(header_path.relative_to(ROOT)),
        "spiffs_model_bytes": len(model_bytes),
        "spiffs_model_kb": round(len(model_bytes) / 1024.0, 3),
        "configured_arena_kb": round(cfg["arena_bytes"] / 1024.0, 2),
        "windows_processed": len(telemetry),
        "anomalies_detected": int(sum(y_pred_w)),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "pc_sim_latency_mean_ms": round(float(np.mean(lats)), 4),
        "pc_sim_latency_p95_ms": round(float(np.percentile(lats, 95)), 4),
        "esp32s3_paper_ref_latency_ms": 549.0 if model_name == "conv_ae" else None,
        "sample_telemetry_head": telemetry[:3],
        "sample_telemetry_anomaly": [r for r in telemetry if r["anomaly"] == 1][:3],
    }

    print(f"[FW-SIM] Model={model_name} | windows={len(telemetry)} | model={summary['spiffs_model_kb']:.2f} KB | arena_cfg={summary['configured_arena_kb']:.0f} KB")
    print(f"[FW-SIM] PC mean latency={summary['pc_sim_latency_mean_ms']:.4f} ms (p95={summary['pc_sim_latency_p95_ms']:.4f} ms) | F1={f1:.4f} (P={prec:.4f}, R={rec:.4f})")
    print("[FW-SIM] Sample UART JSON lines:")
    for line in summary["sample_telemetry_head"][:2] + summary["sample_telemetry_anomaly"][:2]:
        print("  ", json.dumps(line))
    if save_json:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[SAVE] Firmware sim summary -> {save_json}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="PC-side simulation of ESP32-S3 TFLite Micro inference firmware.")
    parser.add_argument("--model", choices=["conv_ae", "lstm_ae"], default="conv_ae")
    parser.add_argument("--stream-csv", type=Path, default=ROOT / "data" / "raw" / "equipment_demo_stream.csv")
    parser.add_argument("--max-steps", type=int, default=720)
    parser.add_argument("--save-json", type=Path, default=ROOT / "firmware" / "sim" / "sim_results.json")
    args = parser.parse_args()
    simulate_firmware(args.model, args.stream_csv, args.max_steps, args.save_json)


if __name__ == "__main__":
    main()
