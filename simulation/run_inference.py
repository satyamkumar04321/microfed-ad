"""PC-side TFLite Micro / LiteRT inference simulation & latency/memory profiling.

Loads the quantized INT8 .tflite models using Google's ai_edge_litert.interpreter
(TFLite / LiteRT Python runtime), runs the complete anomaly detection pipeline on
held-out test data:
    load test CSV/splits -> 24-step windowing -> INT8 model inference ->
    reconstruction error -> anomaly threshold judgment

Measures actual per-inference latency (ms) and peak Python memory delta (KB),
compares against the ESP32-S3 512 KB SRAM budget and the reference paper's
ESP32-S3 Conv-AE inference time (0.549 s / 24-step window), and saves
reports/latency_memory_report.json.

Usage:
    python simulation/run_inference.py
"""

from __future__ import annotations

import json
import platform
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.data_pipeline import SEED, WINDOW_SIZE, prepare_datasets

CONVERSION_DIR = PROJECT_ROOT / "conversion"
REPORTS_DIR = PROJECT_ROOT / "reports"
ESP32_S3_SRAM_KB = 512.0
ESP32_S3_SYSTEM_OVERHEAD_KB = 120.0
REFERENCE_ESP32_S3_CONV_AE_MS = 549.0  # 0.549 s / 24-step window


def run_tflite_pipeline(
    tflite_path: Path,
    X_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    is_conv: bool,
    tensor_arena_kb: float,
    model_size_kb: float,
) -> Dict:
    """Execute full PC-side quantized TFLite inference & measure latency/memory."""
    tracemalloc.start()
    snap_before = tracemalloc.take_snapshot()

    interp = Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]

    in_scale, in_zp = in_det["quantization"]
    out_scale, out_zp = out_det["quantization"]
    in_is_int8 = in_det["dtype"] == np.int8
    out_is_int8 = out_det["dtype"] == np.int8

    def quantize_in(win: np.ndarray) -> np.ndarray:
        arr = win[None, None, :, :] if is_conv else win[None, :, :]
        if in_is_int8:
            return np.clip(np.round(arr / in_scale + in_zp), -128, 127).astype(np.int8)
        return arr.astype(np.float32)

    def dequant_out(raw: np.ndarray) -> np.ndarray:
        if out_is_int8:
            arr = (raw.astype(np.float32) - out_zp) * out_scale
        else:
            arr = raw.astype(np.float32)
        return arr.reshape(X_test.shape[1], X_test.shape[2])

    # Warm-up 15 passes
    warm_in = quantize_in(X_val[0])
    for _ in range(15):
        interp.set_tensor(in_det["index"], warm_in)
        interp.invoke()

    # Calibrate 95th-percentile threshold on normal validation windows (INT8 runtime)
    val_last_errors: List[float] = []
    val_win_errors: List[float] = []
    for i in range(len(X_val)):
        interp.set_tensor(in_det["index"], quantize_in(X_val[i]))
        interp.invoke()
        recon = dequant_out(interp.get_tensor(out_det["index"]))
        abs_err = np.abs(recon - X_val[i])
        val_win_errors.append(float(np.mean(abs_err)))
        val_last_errors.append(float(np.mean(abs_err[-1])))

    thr_win = float(np.percentile(val_win_errors, 95))
    thr_last = float(np.percentile(val_last_errors, 95))

    # Timed test inference pipeline
    latencies_ms: List[float] = []
    test_win_errors: List[float] = []
    test_last_errors: List[float] = []
    for i in range(len(X_test)):
        inp = quantize_in(X_test[i])
        t0 = time.perf_counter()
        interp.set_tensor(in_det["index"], inp)
        interp.invoke()
        raw_out = interp.get_tensor(out_det["index"])
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        recon = dequant_out(raw_out)
        abs_err = np.abs(recon - X_test[i])
        test_win_errors.append(float(np.mean(abs_err)))
        test_last_errors.append(float(np.mean(abs_err[-1])))

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    win_arr = np.asarray(test_win_errors)
    last_arr = np.asarray(test_last_errors)
    preds_last = (last_arr >= thr_last).astype(int)
    preds_win = (win_arr >= thr_win).astype(int)

    total_sram_kb = round(model_size_kb + tensor_arena_kb + ESP32_S3_SYSTEM_OVERHEAD_KB, 2)
    sram_util_pct = round((total_sram_kb / ESP32_S3_SRAM_KB) * 100.0, 2)

    return {
        "model_file": str(tflite_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "quantized_int8": bool(in_is_int8),
        "pc_latency_ms": round(float(np.mean(latencies_ms)), 4),
        "pc_latency_median_ms": round(float(np.median(latencies_ms)), 4),
        "pc_latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 4),
        "pc_latency_min_ms": round(float(np.min(latencies_ms)), 4),
        "pc_latency_max_ms": round(float(np.max(latencies_ms)), 4),
        "pc_peak_python_memory_kb": round(peak_bytes / 1024.0, 2),
        "model_size_kb": round(model_size_kb, 2),
        "tensor_arena_kb": round(tensor_arena_kb, 2),
        "system_overhead_kb": ESP32_S3_SYSTEM_OVERHEAD_KB,
        "total_estimated_sram_kb": total_sram_kb,
        "esp32_s3_sram_budget_kb": ESP32_S3_SRAM_KB,
        "sram_utilization_pct": sram_util_pct,
        "sram_margin_kb": round(ESP32_S3_SRAM_KB - total_sram_kb, 2),
        "fits_esp32_s3": bool(total_sram_kb <= ESP32_S3_SRAM_KB),
        "windows_evaluated": int(len(X_test)),
        "val_mae": round(float(np.mean(val_win_errors)), 6),
        "threshold_window_p95": round(thr_win, 6),
        "threshold_last_step_p95": round(thr_last, 6),
        "roc_auc_window_mae": round(float(roc_auc_score(y_test, win_arr)), 4),
        "roc_auc_last_step_mae": round(float(roc_auc_score(y_test, last_arr)), 4),
        "precision_last_step": round(float(precision_score(y_test, preds_last, zero_division=0)), 4),
        "recall_last_step": round(float(recall_score(y_test, preds_last, zero_division=0)), 4),
        "f1_last_step": round(float(f1_score(y_test, preds_last, zero_division=0)), 4),
        "f1_window_mae": round(float(f1_score(y_test, preds_win, zero_division=0)), 4),
        "anomalies_flagged_last_step": int(np.sum(preds_last)),
        "true_anomalies": int(np.sum(y_test)),
        "input_quant_scale": float(in_scale),
        "input_quant_zp": int(in_zp),
        "output_quant_scale": float(out_scale),
        "output_quant_zp": int(out_zp),
    }


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    print("=== MicroFed-AD Task 3: PC-Side TFLite Micro Inference Simulation ===")

    q_summary_path = REPORTS_DIR / "quantization_summary.json"
    if not q_summary_path.exists():
        raise FileNotFoundError("Missing reports/quantization_summary.json. Run conversion/convert.py first.")
    q_rows = json.loads(q_summary_path.read_text(encoding="utf-8"))
    q_map = {(r["model"], r["precision"]): r for r in q_rows}

    data = prepare_datasets(window_size=WINDOW_SIZE, stride=1, seed=SEED, save_norm=False)
    X_val = data["X_val"]
    X_test = data["X_test"]
    y_test = data["y_test"]

    conv_meta = q_map[("Conv-AE", "INT8")]
    lstm_meta = q_map[("LSTM-AE", "INT8")]

    print("\nRunning INT8 Conv-AE simulation on PC (ai_edge_litert Interpreter)...")
    conv_res = run_tflite_pipeline(
        CONVERSION_DIR / "conv_ae_int8.tflite",
        X_val,
        X_test,
        y_test,
        is_conv=True,
        tensor_arena_kb=conv_meta["tensor_arena_kb"],
        model_size_kb=conv_meta["size_kb"],
    )
    print(
        f"  Conv-AE INT8 | pc_latency={conv_res['pc_latency_ms']:.4f} ms | "
        f"size={conv_res['model_size_kb']} KB | arena={conv_res['tensor_arena_kb']} KB | "
        f"SRAM={conv_res['total_estimated_sram_kb']}/{ESP32_S3_SRAM_KB:.0f} KB | "
        f"AUC(last)={conv_res['roc_auc_last_step_mae']:.4f}"
    )

    print("\nRunning INT8 LSTM-AE simulation on PC (ai_edge_litert Interpreter)...")
    lstm_res = run_tflite_pipeline(
        CONVERSION_DIR / "lstm_ae_int8.tflite",
        X_val,
        X_test,
        y_test,
        is_conv=False,
        tensor_arena_kb=lstm_meta["tensor_arena_kb"],
        model_size_kb=lstm_meta["size_kb"],
    )
    print(
        f"  LSTM-AE INT8 | pc_latency={lstm_res['pc_latency_ms']:.4f} ms | "
        f"size={lstm_res['model_size_kb']} KB | arena={lstm_res['tensor_arena_kb']} KB | "
        f"SRAM={lstm_res['total_estimated_sram_kb']}/{ESP32_S3_SRAM_KB:.0f} KB | "
        f"AUC(last)={lstm_res['roc_auc_last_step_mae']:.4f}"
    )

    # Top-level canonical keys required by Task 3 spec (defaulting to primary edge model: Conv-AE INT8)
    report = {
        "pc_latency_ms": conv_res["pc_latency_ms"],
        "model_size_kb": conv_res["model_size_kb"],
        "tensor_arena_kb": conv_res["tensor_arena_kb"],
        "total_estimated_sram_kb": conv_res["total_estimated_sram_kb"],
        "esp32_s3_sram_budget_kb": ESP32_S3_SRAM_KB,
        "fits_esp32_s3": conv_res["fits_esp32_s3"],
        "reference_esp32_s3_conv_ae_ms": REFERENCE_ESP32_S3_CONV_AE_MS,
        "reference_esp32_s3_note": "Reference paper Conv-AE inference time on ESP32-S3: 0.549s (549 ms) per 24-step window",
        "verification_status": "PC simulation verified; ESP32-S3 hardware deployment is future work",
        "disclaimer": "Measured on PC using TFLite Micro interpreter; hardware latency will differ",
        "runtime": "Google ai-edge-litert (TFLite Python Interpreter)",
        "host_platform": f"{platform.system()} {platform.release()} ({platform.machine()}), Python {platform.python_version()}",
        "window_size": WINDOW_SIZE,
        "models": {
            "conv-ae": conv_res,
            "lstm-ae": lstm_res,
        },
    }

    out_path = REPORTS_DIR / "latency_memory_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved: {out_path}")
    print("Note: Measured on PC using TFLite Micro interpreter; hardware latency will differ.")


if __name__ == "__main__":
    main()
