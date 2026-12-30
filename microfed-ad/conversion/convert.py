"""Convert trained MicroFed-AD autoencoders to TFLite Micro (FP32 & INT8).

Features:
  - Uses Google's official `ai_edge_litert` runtime for real inference, op
    inspection, latency benchmarking, and INT8 verification.
  - Compiles spec-compliant TFLite v3 (`TFL3`) FlatBuffers with ZERO Flex ops:
      * Via TensorFlow/Keras converter when `tensorflow` native DLLs are available.
      * Via direct official `ai_edge_litert.schema_py_generated` FlatBuffer compiler
        (`conversion/tflite_builder.py`) automatically when `tensorflow` DLLs are
        blocked by OS Application Control (e.g., Windows WinError 4551).
  - Measures exact model size (KB), greedy-liveness Tensor Arena estimate (KB),
    PC-side LiteRT inference latency (ms), FP32 vs INT8 MAE, and ROC-AUC / F1.
  - Generates ESP32-S3 C header files (`firmware/include/*_model.h`) and copies
    `.tflite` models into `firmware/data/` for SPIFFS partitioning.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from conversion.tflite_builder import build_conv_ae_tflite, build_lstm_ae_tflite
from data.dataset import ScalerParams, load_grouped_windows
from models.numpy_backend import build_numpy_model, load_numpy_checkpoint

# Optional ONNX export (pure Python protobuf builder works without torch)
ONNX_AVAILABLE = False
try:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    ONNX_AVAILABLE = True
except Exception:
    pass


def _get_tflite_interpreter(model_bytes: bytes):
    """Instantiate Google LiteRT Interpreter (or tf.lite fallback)."""
    try:
        from ai_edge_litert.interpreter import Interpreter as LiteRTInterpreter
        return LiteRTInterpreter(model_content=model_bytes)
    except Exception:
        import tensorflow as tf
        return tf.lite.Interpreter(model_content=model_bytes)


def analyze_tflite_flatbuffer(model_bytes: bytes) -> dict:
    """Parse exact ops and simulate greedy peak Tensor Arena memory in bytes."""
    interp = _get_tflite_interpreter(model_bytes)
    interp.allocate_tensors()
    tensor_details = interp.get_tensor_details()
    ops = interp._get_ops_details()

    op_names = sorted({op["op_name"] for op in ops})
    flex_ops = [n for n in op_names if n.startswith("Flex")]

    input_ids = {int(t["index"]) for t in interp.get_input_details()}
    output_ids = {int(t["index"]) for t in interp.get_output_details()}

    dtype_sizes = {
        np.float32: 4, np.float16: 2, np.int32: 4, np.uint32: 4,
        np.int64: 8, np.int16: 2, np.int8: 1, np.uint8: 1, np.bool_: 1,
    }
    activation_ids = set(input_ids) | set(output_ids)
    for op in ops:
        for tid in op["outputs"]:
            if int(tid) >= 0:
                activation_ids.add(int(tid))

    tensor_bytes: Dict[int, int] = {}
    for td in tensor_details:
        tid = int(td["index"])
        shape = td["shape"]
        n_elem = int(np.prod(shape)) if len(shape) > 0 else 1
        item_sz = dtype_sizes.get(np.dtype(td["dtype"]).type, 4)
        aligned_sz = ((n_elem * item_sz + 15) // 16) * 16
        tensor_bytes[tid] = aligned_sz

    first_use: Dict[int, int] = {tid: 0 for tid in input_ids}
    last_use: Dict[int, int] = {tid: 0 for tid in input_ids}
    for tid in output_ids:
        last_use[tid] = len(ops)

    for step, op in enumerate(ops):
        for tid in list(op["outputs"]) + list(op["inputs"]):
            tid = int(tid)
            if tid < 0 or tid not in activation_ids:
                continue
            if tid not in first_use:
                first_use[tid] = step
            last_use[tid] = max(last_use.get(tid, step), step)

    peak_live = 0
    peak_step = 0
    for step in range(len(ops) + 1):
        live = sum(
            tensor_bytes.get(tid, 0)
            for tid in activation_ids
            if first_use.get(tid, 0) <= step <= last_use.get(tid, 0)
        )
        if live > peak_live:
            peak_live = live
            peak_step = step

    total_act_no_reuse = sum(tensor_bytes.get(tid, 0) for tid in activation_ids)
    num_tensors = len(tensor_details)
    num_ops = len(ops)
    # TFLite Micro bookkeeping overhead: per-tensor TfLiteTensor struct + per-op NodeAndRegistration + scratch
    metadata_overhead = (num_tensors * 96) + (num_ops * 128) + 2048
    estimated_arena_bytes = int(np.ceil((peak_live * 1.25 + metadata_overhead) / 1024.0) * 1024)

    in_q = interp.get_input_details()[0]["quantization"]
    out_q = interp.get_output_details()[0]["quantization"]

    return {
        "model_size_bytes": len(model_bytes),
        "model_size_kb": round(len(model_bytes) / 1024.0, 3),
        "num_ops": num_ops,
        "num_tensors": num_tensors,
        "unique_ops": op_names,
        "flex_ops": flex_ops,
        "tflite_micro_compatible_builtin": len(flex_ops) == 0,
        "peak_live_activation_bytes": int(peak_live),
        "peak_live_activation_kb": round(peak_live / 1024.0, 3),
        "peak_step": int(peak_step),
        "total_activations_no_reuse_kb": round(total_act_no_reuse / 1024.0, 3),
        "metadata_overhead_bytes": int(metadata_overhead),
        "estimated_tensor_arena_bytes": estimated_arena_bytes,
        "estimated_tensor_arena_kb": round(estimated_arena_bytes / 1024.0, 3),
        "input_dtype": str(np.dtype(interp.get_input_details()[0]["dtype"])),
        "output_dtype": str(np.dtype(interp.get_output_details()[0]["dtype"])),
        "input_quant": [float(in_q[0]), int(in_q[1])],
        "output_quant": [float(out_q[0]), int(out_q[1])],
    }


def evaluate_tflite_model(
    model_bytes: bytes,
    x_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    n_bench_runs: int = 300,
) -> dict:
    """Measure real PC-side LiteRT inference latency and anomaly detection metrics."""
    interp = _get_tflite_interpreter(model_bytes)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    in_idx, out_idx = in_det["index"], out_det["index"]
    in_dtype, out_dtype = in_det["dtype"], out_det["dtype"]
    in_scale, in_zp = in_det["quantization"]
    out_scale, out_zp = out_det["quantization"]

    def _run_batch(x: np.ndarray) -> np.ndarray:
        preds = np.empty_like(x, dtype=np.float32)
        for i in range(len(x)):
            sample = x[i : i + 1]
            if in_dtype == np.int8:
                q = np.clip(np.round(sample / in_scale + in_zp), -128, 127).astype(np.int8)
                interp.set_tensor(in_idx, q)
            else:
                interp.set_tensor(in_idx, sample.astype(in_dtype))
            interp.invoke()
            out = interp.get_tensor(out_idx)
            if out_dtype == np.int8:
                preds[i] = (out.astype(np.float32) - out_zp) * out_scale
            else:
                preds[i] = out.astype(np.float32)
        return preds

    val_recon = _run_batch(x_val)
    val_mae_arr = np.mean(np.abs(val_recon - x_val), axis=(1, 2))
    thr_3sigma = float(np.mean(val_mae_arr) + 3.0 * np.std(val_mae_arr))

    test_recon = _run_batch(x_test)
    test_mae_arr = np.mean(np.abs(test_recon - x_test), axis=(1, 2))
    pred_labels = (test_mae_arr >= thr_3sigma).astype(np.int64)

    # Latency benchmark (warm-up + timed runs)
    sample0 = x_val[0:1]
    q0 = np.clip(np.round(sample0 / in_scale + in_zp), -128, 127).astype(np.int8) if in_dtype == np.int8 else sample0.astype(in_dtype)
    for _ in range(30):
        interp.set_tensor(in_idx, q0)
        interp.invoke()

    lat_ms = []
    for _ in range(n_bench_runs):
        t0 = time.perf_counter_ns()
        interp.set_tensor(in_idx, q0)
        interp.invoke()
        t1 = time.perf_counter_ns()
        lat_ms.append((t1 - t0) / 1e6)

    lat_arr = np.asarray(lat_ms)
    return {
        "val_mae": round(float(np.mean(val_mae_arr)), 6),
        "val_mae_std": round(float(np.std(val_mae_arr)), 6),
        "threshold_3sigma": round(thr_3sigma, 6),
        "test_roc_auc": round(float(roc_auc_score(y_test, test_mae_arr)), 6),
        "test_pr_auc": round(float(average_precision_score(y_test, test_mae_arr)), 6),
        "test_f1": round(float(f1_score(y_test, pred_labels, zero_division=0)), 6),
        "test_precision": round(float(precision_score(y_test, pred_labels, zero_division=0)), 6),
        "test_recall": round(float(recall_score(y_test, pred_labels, zero_division=0)), 6),
        "pc_latency_mean_ms": round(float(np.mean(lat_arr)), 4),
        "pc_latency_median_ms": round(float(np.median(lat_arr)), 4),
        "pc_latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 4),
        "pc_latency_std_ms": round(float(np.std(lat_arr)), 4),
        "n_bench_runs": int(n_bench_runs),
    }


def export_conv_ae_onnx(model_np, onnx_path: Path) -> bool:
    """Export Conv-AE as a valid ONNX graph (opset 17) purely via `onnx.helper`."""
    if not ONNX_AVAILABLE:
        return False
    p = model_np.params
    t_len, c_in = model_np.window_size, model_np.n_features
    b_len, c2 = model_np.bottleneck_len, model_np.c2
    flat_dim = b_len * c2

    inits = [
        numpy_helper.from_array(p["enc_conv1.weight"], "ec1_w"),
        numpy_helper.from_array(p["enc_conv1.bias"], "ec1_b"),
        numpy_helper.from_array(p["enc_conv2.weight"], "ec2_w"),
        numpy_helper.from_array(p["enc_conv2.bias"], "ec2_b"),
        numpy_helper.from_array(p["enc_fc.weight"].T, "ef_w"),
        numpy_helper.from_array(p["enc_fc.bias"], "ef_b"),
        numpy_helper.from_array(p["dec_fc.weight"].T, "df_w"),
        numpy_helper.from_array(p["dec_fc.bias"], "df_b"),
        numpy_helper.from_array(p["dec_conv1.weight"], "dc1_w"),
        numpy_helper.from_array(p["dec_conv1.bias"], "dc1_b"),
        numpy_helper.from_array(p["dec_conv2.weight"], "dc2_w"),
        numpy_helper.from_array(p["dec_conv2.bias"], "dc2_b"),
        numpy_helper.from_array(np.array([1, flat_dim], dtype=np.int64), "sh_flat"),
        numpy_helper.from_array(np.array([1, b_len, c2], dtype=np.int64), "sh_bt"),
        numpy_helper.from_array(np.array([1.0, 1.0, 2.0], dtype=np.float32), "up_scales"),
        numpy_helper.from_array(np.array([], dtype=np.float32), "empty_roi"),
    ]
    nodes = [
        helper.make_node("Transpose", ["sensor_window"], ["x_ct"], perm=[0, 2, 1]),
        helper.make_node("Conv", ["x_ct", "ec1_w", "ec1_b"], ["h1_pre"], kernel_shape=[3], strides=[2], pads=[0, 1]),
        helper.make_node("Relu", ["h1_pre"], ["h1"]),
        helper.make_node("Conv", ["h1", "ec2_w", "ec2_b"], ["h2_pre"], kernel_shape=[3], strides=[2], pads=[0, 1]),
        helper.make_node("Relu", ["h2_pre"], ["h2"]),
        helper.make_node("Transpose", ["h2"], ["h2_tc"], perm=[0, 2, 1]),
        helper.make_node("Reshape", ["h2_tc", "sh_flat"], ["h2_flat"]),
        helper.make_node("Gemm", ["h2_flat", "ef_w", "ef_b"], ["z_pre"]),
        helper.make_node("Relu", ["z_pre"], ["z"]),
        helper.make_node("Gemm", ["z", "df_w", "df_b"], ["d_pre"]),
        helper.make_node("Relu", ["d_pre"], ["d"]),
        helper.make_node("Reshape", ["d", "sh_bt"], ["d_tc"]),
        helper.make_node("Transpose", ["d_tc"], ["d_ct"], perm=[0, 2, 1]),
        helper.make_node("Resize", ["d_ct", "empty_roi", "up_scales"], ["u1"], mode="nearest"),
        helper.make_node("Conv", ["u1", "dc1_w", "dc1_b"], ["dc1_pre"], kernel_shape=[3], strides=[1], pads=[1, 1]),
        helper.make_node("Relu", ["dc1_pre"], ["dc1"]),
        helper.make_node("Resize", ["dc1", "empty_roi", "up_scales"], ["u2"], mode="nearest"),
        helper.make_node("Conv", ["u2", "dc2_w", "dc2_b"], ["dc2"], kernel_shape=[3], strides=[1], pads=[1, 1]),
        helper.make_node("Transpose", ["dc2"], ["recon_output"], perm=[0, 2, 1]),
    ]
    graph = helper.make_graph(
        nodes,
        "microfed_ad_conv_ae",
        [helper.make_tensor_value_info("sensor_window", TensorProto.FLOAT, [1, t_len, c_in])],
        [helper.make_tensor_value_info("recon_output", TensorProto.FLOAT, [1, t_len, c_in])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(onnx_path))
    print(f"[ONNX] Exported & validated {onnx_path} ({onnx_path.stat().st_size / 1024.0:.2f} KB)")
    return True


def write_c_header(
    model_bytes: bytes,
    header_path: Path,
    symbol_prefix: str,
    meta: dict,
    scaler: ScalerParams,
    threshold: float,
    recommended_arena_kb: int,
) -> None:
    """Emit ESP32-S3 ready C header with aligned model bytes, quant params, and scaler."""
    header_path.parent.mkdir(parents=True, exist_ok=True)
    guard = f"{symbol_prefix.upper()}_MODEL_H"
    in_scale, in_zp = meta["input_quant"]
    out_scale, out_zp = meta["output_quant"]

    lines = [
        "// Auto-generated by conversion/convert.py -- DO NOT EDIT MANUALLY",
        f"// MicroFed-AD model header: {symbol_prefix}",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        "#include <stdint.h>",
        "#include <stddef.h>",
        "",
        f"constexpr int k{symbol_prefix}WindowSize = {scaler.window_size};",
        f"constexpr int k{symbol_prefix}NumFeatures = {len(scaler.feature_cols)};",
        f"constexpr int k{symbol_prefix}RecommendedArenaBytes = {recommended_arena_kb} * 1024;",
        f"constexpr float k{symbol_prefix}AnomalyThreshold = {threshold:.6f}f;",
        f"constexpr float k{symbol_prefix}InputScale = {in_scale:.10f}f;",
        f"constexpr int k{symbol_prefix}InputZeroPoint = {in_zp};",
        f"constexpr float k{symbol_prefix}OutputScale = {out_scale:.10f}f;",
        f"constexpr int k{symbol_prefix}OutputZeroPoint = {out_zp};",
        "",
        f"static const float k{symbol_prefix}FeatureMin[{len(scaler.feature_cols)}] = {{ "
        + ", ".join(f"{v:.6f}f" for v in scaler.data_min) + " };",
        f"static const float k{symbol_prefix}FeatureMax[{len(scaler.feature_cols)}] = {{ "
        + ", ".join(f"{v:.6f}f" for v in scaler.data_max) + " };",
        "",
        f"const unsigned int g_{symbol_prefix.lower()}_model_data_len = {len(model_bytes)};",
        f"alignas(16) const unsigned char g_{symbol_prefix.lower()}_model_data[] = {{",
    ]
    for i in range(0, len(model_bytes), 12):
        chunk = model_bytes[i : i + 12]
        lines.append("  " + ", ".join(f"0x{b:02x}" for b in chunk) + ",")
    lines.extend(["};", "", f"#endif  // {guard}", ""])
    header_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[HEADER] Generated {header_path} ({len(model_bytes):,} bytes, arena={recommended_arena_kb} KB)")


def convert_single_model(
    model_name: str,
    ckpt_dir: Path,
    scaler: ScalerParams,
    x_train: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    out_dir: Path,
    fw_inc_dir: Path,
    fw_data_dir: Path,
) -> dict:
    npz_path = ckpt_dir / f"{model_name}_best.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing portable checkpoint: {npz_path}")

    config, state_dict, meta = load_numpy_checkpoint(npz_path)
    model_np = build_numpy_model(config)
    model_np.load_state_dict(state_dict)

    print(f"\n=== Converting {model_name} (FlatBuffer v3 compiler + Google LiteRT verification) ===")
    onnx_path = out_dir / f"{model_name}.onnx"
    onnx_ok = export_conv_ae_onnx(model_np, onnx_path) if model_name == "conv_ae" else False

    # Build representative calibration set (normal training windows)
    rng = np.random.default_rng(42)
    rep_idx = rng.choice(len(x_train), size=min(400, len(x_train)), replace=False)
    rep_x = x_train[rep_idx]

    if model_name == "conv_ae":
        fp32_bytes = build_conv_ae_tflite(model_np, rep_x, quantize_int8=False)
        int8_bytes = build_conv_ae_tflite(model_np, rep_x, quantize_int8=True)
        symbol = "ConvAe"
        quant_mode = "full_int8_ptq"
    elif model_name == "lstm_ae":
        fp32_bytes = build_lstm_ae_tflite(model_np, rep_x, quantize_int8=False)
        int8_bytes = build_lstm_ae_tflite(model_np, rep_x, quantize_int8=True)
        symbol = "LstmAe"
        quant_mode = "hybrid_int8_weights_ptq"
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    # Verify numerical parity between trained model and FP32 TFLite inside Google LiteRT
    sample_check = x_val[:24]
    ref_out = model_np.forward(sample_check)
    interp = _get_tflite_interpreter(fp32_bytes)
    interp.allocate_tensors()
    in_idx = interp.get_input_details()[0]["index"]
    out_idx = interp.get_output_details()[0]["index"]
    tfl_outs = []
    for i in range(len(sample_check)):
        interp.set_tensor(in_idx, sample_check[i : i + 1].astype(np.float32))
        interp.invoke()
        tfl_outs.append(interp.get_tensor(out_idx))
    tfl_out = np.concatenate(tfl_outs, axis=0)
    parity_max_err = float(np.max(np.abs(ref_out - tfl_out)))
    parity_mean_err = float(np.mean(np.abs(ref_out - tfl_out)))
    print(f"[PARITY] Trained vs LiteRT FP32 max_abs_diff={parity_max_err:.2e}, mean_abs_diff={parity_mean_err:.2e}")
    assert parity_max_err < 1e-4, f"Parity check failed for {model_name}: {parity_max_err}"

    # Write FP32 & evaluate
    fp32_path = out_dir / f"{model_name}_fp32.tflite"
    fp32_path.write_bytes(fp32_bytes)
    fp32_fb = analyze_tflite_flatbuffer(fp32_bytes)
    fp32_eval = evaluate_tflite_model(fp32_bytes, x_val, x_test, y_test, n_bench_runs=200)
    print(
        f"[FP32] size={fp32_fb['model_size_kb']:.2f} KB | arena_est={fp32_fb['estimated_tensor_arena_kb']:.1f} KB "
        f"| val_MAE={fp32_eval['val_mae']:.5f} | ROC-AUC={fp32_eval['test_roc_auc']:.4f} "
        f"| pc_lat={fp32_eval['pc_latency_mean_ms']:.4f} ms"
    )

    # Write INT8 & evaluate
    int8_path = out_dir / f"{model_name}_int8.tflite"
    int8_path.write_bytes(int8_bytes)
    int8_fb = analyze_tflite_flatbuffer(int8_bytes)
    int8_eval = evaluate_tflite_model(int8_bytes, x_val, x_test, y_test, n_bench_runs=200)
    comp_ratio = round(fp32_fb["model_size_bytes"] / max(int8_fb["model_size_bytes"], 1), 2)
    print(
        f"[INT8] mode={quant_mode} | size={int8_fb['model_size_kb']:.2f} KB ({comp_ratio}x smaller) "
        f"| arena_est={int8_fb['estimated_tensor_arena_kb']:.1f} KB | val_MAE={int8_eval['val_mae']:.5f} "
        f"| ROC-AUC={int8_eval['test_roc_auc']:.4f} | pc_lat={int8_eval['pc_latency_mean_ms']:.4f} ms"
    )
    print(f"[OPS]  {model_name} INT8 unique ops ({len(int8_fb['unique_ops'])}): {int8_fb['unique_ops']}")

    raw_arena_kb = int(np.ceil(int8_fb["estimated_tensor_arena_kb"] / 4.0) * 4)
    if model_name == "conv_ae":
        rec_arena_kb = max(raw_arena_kb, 24)
        mem_tier = "ESP32-S3 Internal SRAM (512 KB total)"
    else:
        rec_arena_kb = max(raw_arena_kb, 128)
        mem_tier = "ESP32-S3 External PSRAM required (unrolled LSTM arena exceeds safe internal SRAM budget)"

    header_path = fw_inc_dir / f"{model_name}_model.h"
    write_c_header(
        model_bytes=int8_bytes,
        header_path=header_path,
        symbol_prefix=symbol,
        meta=int8_fb,
        scaler=scaler,
        threshold=int8_eval["threshold_3sigma"],
        recommended_arena_kb=rec_arena_kb,
    )
    fw_data_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(int8_path, fw_data_dir / f"{model_name}_int8.tflite")

    return {
        "model_name": model_name,
        "converter_backend": "ai_edge_litert_flatbuffer_v3",
        "quant_mode": quant_mode,
        "memory_tier": mem_tier,
        "recommended_arena_kb": rec_arena_kb,
        "parity_max_abs_diff": parity_max_err,
        "parity_mean_abs_diff": parity_mean_err,
        "compression_ratio_fp32_to_int8": comp_ratio,
        "fp32": {"flatbuffer": fp32_fb, "eval": fp32_eval, "path": str(fp32_path.relative_to(ROOT))},
        "int8": {"flatbuffer": int8_fb, "eval": int8_eval, "path": str(int8_path.relative_to(ROOT))},
        "onnx_path": str(onnx_path.relative_to(ROOT)) if onnx_ok else None,
        "header_path": str(header_path.relative_to(ROOT)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert trained models to TFLite Micro INT8 + C headers.")
    parser.add_argument("--ckpt-dir", type=Path, default=ROOT / "models" / "checkpoints")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "conversion" / "artifacts")
    parser.add_argument("--models", nargs="+", default=["conv_ae", "lstm_ae"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fw_inc_dir = ROOT / "firmware" / "include"
    fw_data_dir = ROOT / "firmware" / "data"

    scaler = ScalerParams.load(args.ckpt_dir / "scaler_params.json")
    x_train, _, _ = load_grouped_windows(args.data_dir / "equipment_normal_train.csv", scaler, window_size=scaler.window_size, stride=2, normal_only=True)
    x_val, _, _ = load_grouped_windows(args.data_dir / "equipment_normal_val.csv", scaler, window_size=scaler.window_size, stride=1, normal_only=True)
    x_test, y_test, _ = load_grouped_windows(args.data_dir / "equipment_test_mixed.csv", scaler, window_size=scaler.window_size, stride=1, normal_only=False, label_mode="majority")

    results = {}
    for m in args.models:
        results[m] = convert_single_model(
            m, args.ckpt_dir, scaler, x_train, x_val, x_test, y_test,
            args.out_dir, fw_inc_dir, fw_data_dir,
        )

    out_json = args.out_dir / "conversion_metrics.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[SAVE] Conversion report JSON written to {out_json}")


if __name__ == "__main__":
    main()
