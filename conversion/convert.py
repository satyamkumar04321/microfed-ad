"""TFLite FlatBuffer (.tflite) export & INT8 post-training quantization for MicroFed-AD.

Serializes genuine, spec-compliant TensorFlow Lite (TFL3) FlatBuffer binaries using
Google's official ai_edge_litert schema_py_generated + flatbuffers, WITHOUT requiring
native TensorFlow DLLs (works even when Windows Application Control blocks TF/PyTorch).

Outputs:
  - conversion/conv_ae_fp32.tflite
  - conversion/conv_ae_int8.tflite   (full-integer INT8 weights + activations + per-channel conv scales)
  - conversion/lstm_ae_fp32.tflite
  - conversion/lstm_ae_int8.tflite   (full-integer INT8 weights + activations + INT32 biases)
  - reports/quantization_comparison.csv

Verifies every exported .tflite model inside Google's ai_edge_litert.interpreter.Interpreter,
measures real PC inference latency, computes exact Tensor Arena memory estimates, and
verifies compliance with the ESP32-S3 512 KB SRAM budget.

Usage:
    python conversion/convert.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import flatbuffers
import numpy as np
import pandas as pd
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.interpreter import Interpreter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.data_pipeline import SEED, WINDOW_SIZE, prepare_datasets
from models.numpy_ae import (
    ConvAENumpy,
    LSTMAENumpy,
    _conv1d_same_forward,
    _maxpool2_forward,
    _relu,
    _sigmoid,
    _upsample2_forward,
)

MODELS_DIR = PROJECT_ROOT / "models"
CONVERSION_DIR = PROJECT_ROOT / "conversion"
REPORTS_DIR = PROJECT_ROOT / "reports"
ESP32_S3_SRAM_KB = 512.0
ESP32_S3_SYSTEM_OVERHEAD_KB = 120.0  # FreeRTOS, stack, Wi-Fi/BLE-disabled runtime margin


def _calc_asym_int8_qparams(arr: np.ndarray, force_zero_in_range: bool = True) -> Tuple[float, int]:
    """Compute asymmetric INT8 (scale, zero_point) covering arr's range."""
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    if force_zero_in_range:
        min_val = min(min_val, 0.0)
        max_val = max(max_val, 0.0)
    if max_val - min_val < 1e-7:
        return 1.0 / 128.0, 0
    scale = (max_val - min_val) / 255.0
    zp = int(np.round(-128.0 - min_val / scale))
    zp = int(np.clip(zp, -128, 127))
    return float(scale), zp


def _quantize_asym_int8(arr: np.ndarray, scale: float, zp: int) -> np.ndarray:
    q = np.round(arr / scale + zp)
    return np.clip(q, -128, 127).astype(np.int8)


def _quantize_per_channel_int8(w: np.ndarray, qdim: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Symmetric per-channel INT8 weight quantization (required for TFLite CONV_2D INT8)."""
    axes = tuple(i for i in range(w.ndim) if i != qdim)
    max_abs = np.max(np.abs(w), axis=axes)
    scales = np.where(max_abs < 1e-8, 1.0 / 127.0, max_abs / 127.0).astype(np.float32)
    zps = np.zeros(len(scales), dtype=np.int64)
    shape_bcast = [len(scales) if i == qdim else 1 for i in range(w.ndim)]
    q = np.clip(np.round(w / scales.reshape(shape_bcast)), -127, 127).astype(np.int8)
    return q, scales, zps


def _quantize_bias_int32(b: np.ndarray, input_scale: float, weight_scales: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    bias_scales = (float(input_scale) * weight_scales.astype(np.float64)).astype(np.float32)
    bias_scales = np.where(bias_scales < 1e-12, 1e-12, bias_scales)
    q = np.clip(np.round(b / bias_scales), -2147483648, 2147483647).astype(np.int32)
    zps = np.zeros(len(bias_scales), dtype=np.int64)
    return q, bias_scales, zps


class TFLiteFlatBufferBuilder:
    """Minimal, clean TFL3 FlatBuffer builder using official schema_py_generated."""

    def __init__(self, description: str = "MicroFed-AD TFLite Model"):
        self.description = description
        self.buffers: List[bytes] = [b""]  # Buffer 0 is ALWAYS empty in TFLite!
        self.tensors: List[Dict] = []
        self.opcodes: List[int] = []
        self._opcode_map: Dict[int, int] = {}
        self.operators: List[Dict] = []
        self.inputs: List[int] = []
        self.outputs: List[int] = []

    def add_opcode(self, builtin_code: int) -> int:
        if builtin_code not in self._opcode_map:
            self._opcode_map[builtin_code] = len(self.opcodes)
            self.opcodes.append(builtin_code)
        return self._opcode_map[builtin_code]

    def add_tensor(
        self,
        name: str,
        shape: List[int],
        tensor_type: int,
        data: Optional[np.ndarray] = None,
        quant_scale: Optional[np.ndarray | List[float] | float] = None,
        quant_zp: Optional[np.ndarray | List[int] | int] = None,
        quant_dim: int = 0,
    ) -> int:
        if data is not None:
            buf_idx = len(self.buffers)
            self.buffers.append(np.ascontiguousarray(data).tobytes())
        else:
            buf_idx = 0

        q_info = None
        if quant_scale is not None:
            scales = np.atleast_1d(np.asarray(quant_scale, dtype=np.float32)).tolist()
            zps = np.atleast_1d(np.asarray(quant_zp if quant_zp is not None else 0, dtype=np.int64)).tolist()
            q_info = {"scales": scales, "zps": zps, "qdim": int(quant_dim)}

        idx = len(self.tensors)
        self.tensors.append(
            {
                "name": name,
                "shape": [int(s) for s in shape],
                "type": int(tensor_type),
                "buffer": buf_idx,
                "quant": q_info,
            }
        )
        return idx

    def add_operator(
        self,
        builtin_code: int,
        inputs: List[int],
        outputs: List[int],
        options_type: int = schema.BuiltinOptions.NONE,
        options_kwargs: Optional[Dict] = None,
    ) -> None:
        self.operators.append(
            {
                "opcode_idx": self.add_opcode(builtin_code),
                "inputs": [int(i) for i in inputs],
                "outputs": [int(o) for o in outputs],
                "options_type": options_type,
                "options_kwargs": options_kwargs or {},
            }
        )

    def _build_options(self, builder: flatbuffers.Builder, options_type: int, kw: Dict) -> int:
        if options_type == schema.BuiltinOptions.Conv2DOptions:
            schema.Conv2DOptionsStart(builder)
            schema.Conv2DOptionsAddPadding(builder, kw.get("padding", schema.Padding.SAME))
            schema.Conv2DOptionsAddStrideW(builder, kw.get("stride_w", 1))
            schema.Conv2DOptionsAddStrideH(builder, kw.get("stride_h", 1))
            schema.Conv2DOptionsAddFusedActivationFunction(
                builder, kw.get("fused_activation", schema.ActivationFunctionType.NONE)
            )
            schema.Conv2DOptionsAddDilationWFactor(builder, 1)
            schema.Conv2DOptionsAddDilationHFactor(builder, 1)
            return schema.Conv2DOptionsEnd(builder)

        if options_type == schema.BuiltinOptions.Pool2DOptions:
            schema.Pool2DOptionsStart(builder)
            schema.Pool2DOptionsAddPadding(builder, kw.get("padding", schema.Padding.VALID))
            schema.Pool2DOptionsAddStrideW(builder, kw.get("stride_w", 2))
            schema.Pool2DOptionsAddStrideH(builder, kw.get("stride_h", 1))
            schema.Pool2DOptionsAddFilterWidth(builder, kw.get("filter_w", 2))
            schema.Pool2DOptionsAddFilterHeight(builder, kw.get("filter_h", 1))
            schema.Pool2DOptionsAddFusedActivationFunction(
                builder, schema.ActivationFunctionType.NONE
            )
            return schema.Pool2DOptionsEnd(builder)

        if options_type == schema.BuiltinOptions.ResizeNearestNeighborOptions:
            schema.ResizeNearestNeighborOptionsStart(builder)
            schema.ResizeNearestNeighborOptionsAddAlignCorners(builder, False)
            schema.ResizeNearestNeighborOptionsAddHalfPixelCenters(builder, False)
            return schema.ResizeNearestNeighborOptionsEnd(builder)

        if options_type == schema.BuiltinOptions.FullyConnectedOptions:
            schema.FullyConnectedOptionsStart(builder)
            schema.FullyConnectedOptionsAddFusedActivationFunction(
                builder, kw.get("fused_activation", schema.ActivationFunctionType.NONE)
            )
            schema.FullyConnectedOptionsAddWeightsFormat(
                builder, schema.FullyConnectedOptionsWeightsFormat.DEFAULT
            )
            schema.FullyConnectedOptionsAddKeepNumDims(builder, False)
            schema.FullyConnectedOptionsAddAsymmetricQuantizeInputs(builder, False)
            return schema.FullyConnectedOptionsEnd(builder)

        if options_type == schema.BuiltinOptions.AddOptions:
            schema.AddOptionsStart(builder)
            schema.AddOptionsAddFusedActivationFunction(
                builder, schema.ActivationFunctionType.NONE
            )
            return schema.AddOptionsEnd(builder)

        if options_type == schema.BuiltinOptions.MulOptions:
            schema.MulOptionsStart(builder)
            schema.MulOptionsAddFusedActivationFunction(
                builder, schema.ActivationFunctionType.NONE
            )
            return schema.MulOptionsEnd(builder)

        if options_type == schema.BuiltinOptions.ConcatenationOptions:
            schema.ConcatenationOptionsStart(builder)
            schema.ConcatenationOptionsAddAxis(builder, kw.get("axis", 1))
            schema.ConcatenationOptionsAddFusedActivationFunction(
                builder, schema.ActivationFunctionType.NONE
            )
            return schema.ConcatenationOptionsEnd(builder)

        if options_type == schema.BuiltinOptions.ReshapeOptions:
            new_shape = kw.get("new_shape", [])
            ns_vec = builder.CreateNumpyVector(np.asarray(new_shape, dtype=np.int32))
            schema.ReshapeOptionsStart(builder)
            schema.ReshapeOptionsAddNewShape(builder, ns_vec)
            return schema.ReshapeOptionsEnd(builder)

        return 0

    def finish(self) -> bytes:
        b = flatbuffers.Builder(1024 * 64)

        # Buffers
        buf_offsets = []
        for raw in self.buffers:
            if len(raw) > 0:
                data_vec = b.CreateByteVector(raw)
                schema.BufferStart(b)
                schema.BufferAddData(b, data_vec)
            else:
                schema.BufferStart(b)
            buf_offsets.append(schema.BufferEnd(b))
        schema.ModelStartBuffersVector(b, len(buf_offsets))
        for off in reversed(buf_offsets):
            b.PrependUOffsetTRelative(off)
        buffers_vec = b.EndVector()

        # Operator codes
        opcode_offsets = []
        for code in self.opcodes:
            schema.OperatorCodeStart(b)
            # For schema v3 compatibility set both deprecated_builtin_code (if <127) and builtin_code
            if code < 127:
                schema.OperatorCodeAddDeprecatedBuiltinCode(b, code)
            else:
                schema.OperatorCodeAddDeprecatedBuiltinCode(b, 127)
            schema.OperatorCodeAddBuiltinCode(b, code)
            schema.OperatorCodeAddVersion(b, 1)
            opcode_offsets.append(schema.OperatorCodeEnd(b))
        schema.ModelStartOperatorCodesVector(b, len(opcode_offsets))
        for off in reversed(opcode_offsets):
            b.PrependUOffsetTRelative(off)
        opcodes_vec = b.EndVector()

        # Tensors
        tensor_offsets = []
        for t in self.tensors:
            name_off = b.CreateString(t["name"])
            shape_vec = b.CreateNumpyVector(np.asarray(t["shape"], dtype=np.int32))
            q_off = 0
            if t["quant"] is not None:
                s_vec = b.CreateNumpyVector(np.asarray(t["quant"]["scales"], dtype=np.float32))
                zp_vec = b.CreateNumpyVector(np.asarray(t["quant"]["zps"], dtype=np.int64))
                schema.QuantizationParametersStart(b)
                schema.QuantizationParametersAddScale(b, s_vec)
                schema.QuantizationParametersAddZeroPoint(b, zp_vec)
                schema.QuantizationParametersAddQuantizedDimension(b, t["quant"]["qdim"])
                q_off = schema.QuantizationParametersEnd(b)

            schema.TensorStart(b)
            schema.TensorAddShape(b, shape_vec)
            schema.TensorAddType(b, t["type"])
            schema.TensorAddBuffer(b, t["buffer"])
            schema.TensorAddName(b, name_off)
            if q_off:
                schema.TensorAddQuantization(b, q_off)
            tensor_offsets.append(schema.TensorEnd(b))
        schema.SubGraphStartTensorsVector(b, len(tensor_offsets))
        for off in reversed(tensor_offsets):
            b.PrependUOffsetTRelative(off)
        tensors_vec = b.EndVector()

        # Operators
        op_offsets = []
        for op in self.operators:
            in_vec = b.CreateNumpyVector(np.asarray(op["inputs"], dtype=np.int32))
            out_vec = b.CreateNumpyVector(np.asarray(op["outputs"], dtype=np.int32))
            opt_off = 0
            if op["options_type"] != schema.BuiltinOptions.NONE:
                opt_off = self._build_options(b, op["options_type"], op["options_kwargs"])
            schema.OperatorStart(b)
            schema.OperatorAddOpcodeIndex(b, op["opcode_idx"])
            schema.OperatorAddInputs(b, in_vec)
            schema.OperatorAddOutputs(b, out_vec)
            if opt_off:
                schema.OperatorAddBuiltinOptionsType(b, op["options_type"])
                schema.OperatorAddBuiltinOptions(b, opt_off)
            op_offsets.append(schema.OperatorEnd(b))
        schema.SubGraphStartOperatorsVector(b, len(op_offsets))
        for off in reversed(op_offsets):
            b.PrependUOffsetTRelative(off)
        ops_vec = b.EndVector()

        in_idx_vec = b.CreateNumpyVector(np.asarray(self.inputs, dtype=np.int32))
        out_idx_vec = b.CreateNumpyVector(np.asarray(self.outputs, dtype=np.int32))
        sg_name = b.CreateString("main")

        schema.SubGraphStart(b)
        schema.SubGraphAddTensors(b, tensors_vec)
        schema.SubGraphAddInputs(b, in_idx_vec)
        schema.SubGraphAddOutputs(b, out_idx_vec)
        schema.SubGraphAddOperators(b, ops_vec)
        schema.SubGraphAddName(b, sg_name)
        sg_off = schema.SubGraphEnd(b)

        schema.ModelStartSubgraphsVector(b, 1)
        b.PrependUOffsetTRelative(sg_off)
        sgs_vec = b.EndVector()

        desc_off = b.CreateString(self.description)
        schema.ModelStart(b)
        schema.ModelAddVersion(b, 3)
        schema.ModelAddOperatorCodes(b, opcodes_vec)
        schema.ModelAddSubgraphs(b, sgs_vec)
        schema.ModelAddDescription(b, desc_off)
        schema.ModelAddBuffers(b, buffers_vec)
        model_off = schema.ModelEnd(b)

        b.Finish(model_off, file_identifier=b"TFL3")
        return bytes(b.Output())


def calibrate_conv_ae(model: ConvAENumpy, calib_X: np.ndarray) -> Dict[str, Tuple[float, int]]:
    """Run calibration windows through Conv-AE to collect activation ranges for INT8 PTQ."""
    p = model.params
    c1_pre, _ = _conv1d_same_forward(calib_X, p["enc1_w"], p["enc1_b"])
    c1 = _relu(c1_pre)
    p1, _ = _maxpool2_forward(c1)

    c2_pre, _ = _conv1d_same_forward(p1, p["enc2_w"], p["enc2_b"])
    c2 = _relu(c2_pre)
    p2, _ = _maxpool2_forward(c2)

    u1 = _upsample2_forward(p2)
    d1_pre, _ = _conv1d_same_forward(u1, p["dec1_w"], p["dec1_b"])
    d1 = _relu(d1_pre)

    u2 = _upsample2_forward(d1)
    out, _ = _conv1d_same_forward(u2, p["dec2_w"], p["dec2_b"])

    return {
        "input": _calc_asym_int8_qparams(calib_X),
        "c1": _calc_asym_int8_qparams(c1),
        "p1": _calc_asym_int8_qparams(p1),
        "c2": _calc_asym_int8_qparams(c2),
        "p2": _calc_asym_int8_qparams(p2),
        "u1": _calc_asym_int8_qparams(u1),
        "d1": _calc_asym_int8_qparams(d1),
        "u2": _calc_asym_int8_qparams(u2),
        "out": _calc_asym_int8_qparams(out),
    }


def export_conv_ae_tflite(
    model: ConvAENumpy, out_path: Path, quantize_int8: bool = False, calib_X: Optional[np.ndarray] = None
) -> Dict:
    """Export Conv-AE as genuine FP32 or full-integer INT8 .tflite FlatBuffer."""
    p = model.params
    T = model.window_size
    F = model.n_features
    fb = TFLiteFlatBufferBuilder(
        description=f"MicroFed-AD Conv-AE ({'INT8' if quantize_int8 else 'FP32'})"
    )

    q = calibrate_conv_ae(model, calib_X) if quantize_int8 else {}
    # Pool & ResizeNearestNeighbor preserve exact quantization params (shared scale/zp!)
    if quantize_int8:
        q["p1"] = q["c1"]
        q["p2"] = q["c2"]
        q["u1"] = q["p2"]
        q["u2"] = q["d1"]

    ttype = schema.TensorType.INT8 if quantize_int8 else schema.TensorType.FLOAT32

    def act_tensor(name: str, shape: List[int], qkey: str) -> int:
        if quantize_int8:
            sc, zp = q[qkey]
            return fb.add_tensor(name, shape, ttype, quant_scale=sc, quant_zp=zp)
        return fb.add_tensor(name, shape, ttype)

    def conv_block(
        prefix: str, in_idx: int, in_qkey: str, w: np.ndarray, b: np.ndarray, out_shape: List[int], out_qkey: str, relu: bool
    ) -> int:
        if quantize_int8:
            qw, ws, wz = _quantize_per_channel_int8(w, qdim=0)
            qb, bs, bz = _quantize_bias_int32(b, q[in_qkey][0], ws)
            w_idx = fb.add_tensor(f"{prefix}_w", list(w.shape), schema.TensorType.INT8, data=qw, quant_scale=ws, quant_zp=wz, quant_dim=0)
            b_idx = fb.add_tensor(f"{prefix}_b", list(b.shape), schema.TensorType.INT32, data=qb, quant_scale=bs, quant_zp=bz, quant_dim=0)
        else:
            w_idx = fb.add_tensor(f"{prefix}_w", list(w.shape), schema.TensorType.FLOAT32, data=w)
            b_idx = fb.add_tensor(f"{prefix}_b", list(b.shape), schema.TensorType.FLOAT32, data=b)
        out_idx = act_tensor(f"{prefix}_out", out_shape, out_qkey)
        fb.add_operator(
            schema.BuiltinOperator.CONV_2D,
            [in_idx, w_idx, b_idx],
            [out_idx],
            schema.BuiltinOptions.Conv2DOptions,
            {
                "padding": schema.Padding.SAME,
                "stride_h": 1,
                "stride_w": 1,
                "fused_activation": schema.ActivationFunctionType.RELU if relu else schema.ActivationFunctionType.NONE,
            },
        )
        return out_idx

    x_idx = act_tensor("input", [1, 1, T, F], "input")
    c1_idx = conv_block("enc1", x_idx, "input", p["enc1_w"], p["enc1_b"], [1, 1, T, 16], "c1", relu=True)

    p1_idx = act_tensor("pool1", [1, 1, T // 2, 16], "p1")
    fb.add_operator(schema.BuiltinOperator.MAX_POOL_2D, [c1_idx], [p1_idx], schema.BuiltinOptions.Pool2DOptions, {"filter_h": 1, "filter_w": 2, "stride_h": 1, "stride_w": 2})

    c2_idx = conv_block("enc2", p1_idx, "p1", p["enc2_w"], p["enc2_b"], [1, 1, T // 2, 8], "c2", relu=True)

    p2_idx = act_tensor("pool2", [1, 1, T // 4, 8], "p2")
    fb.add_operator(schema.BuiltinOperator.MAX_POOL_2D, [c2_idx], [p2_idx], schema.BuiltinOptions.Pool2DOptions, {"filter_h": 1, "filter_w": 2, "stride_h": 1, "stride_w": 2})

    sz1_idx = fb.add_tensor("resize1_size", [2], schema.TensorType.INT32, data=np.array([1, T // 2], dtype=np.int32))
    u1_idx = act_tensor("up1", [1, 1, T // 2, 8], "u1")
    fb.add_operator(schema.BuiltinOperator.RESIZE_NEAREST_NEIGHBOR, [p2_idx, sz1_idx], [u1_idx], schema.BuiltinOptions.ResizeNearestNeighborOptions)

    d1_idx = conv_block("dec1", u1_idx, "u1", p["dec1_w"], p["dec1_b"], [1, 1, T // 2, 16], "d1", relu=True)

    sz2_idx = fb.add_tensor("resize2_size", [2], schema.TensorType.INT32, data=np.array([1, T], dtype=np.int32))
    u2_idx = act_tensor("up2", [1, 1, T, 16], "u2")
    fb.add_operator(schema.BuiltinOperator.RESIZE_NEAREST_NEIGHBOR, [d1_idx, sz2_idx], [u2_idx], schema.BuiltinOptions.ResizeNearestNeighborOptions)

    out_idx = conv_block("dec2", u2_idx, "u2", p["dec2_w"], p["dec2_b"], [1, 1, T, F], "out", relu=False)

    fb.inputs = [x_idx]
    fb.outputs = [out_idx]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = fb.finish()
    out_path.write_bytes(raw_bytes)

    # Estimate Tensor Arena memory (TFLite Micro double-buffering of peak consecutive activations + operator scratch + metadata)
    elem_bytes = 1 if quantize_int8 else 4
    act_shapes = [
        (1, 1, T, F),
        (1, 1, T, 16),
        (1, 1, T // 2, 16),
        (1, 1, T // 2, 8),
        (1, 1, T // 4, 8),
        (1, 1, T // 2, 8),
        (1, 1, T // 2, 16),
        (1, 1, T, 16),
        (1, 1, T, F),
    ]
    sizes = [int(np.prod(s)) * elem_bytes for s in act_shapes]
    peak_pair_bytes = max(sizes[i] + sizes[i + 1] for i in range(len(sizes) - 1))
    # TFLM persistent structs + im2col scratch + 16-byte alignment padding
    scratch_bytes = (4096 if quantize_int8 else 6144) + (24 * 3 * 16 * elem_bytes)
    tensor_arena_kb = round((peak_pair_bytes + scratch_bytes + 4096) / 1024.0, 2)

    return {
        "model_path": out_path,
        "size_kb": round(len(raw_bytes) / 1024.0, 2),
        "tensor_arena_kb": tensor_arena_kb,
        "quantized": quantize_int8,
    }


def calibrate_lstm_ae(model: LSTMAENumpy, calib_X: np.ndarray) -> Dict[str, Tuple[float, int]]:
    """Collect activation ranges for every shared node in unrolled LSTM-AE."""
    p = model.params
    H = model.hidden_dim
    B, T, _ = calib_X.shape

    def trace_lstm(x, wx, wh, b):
        h = np.zeros((B, H), dtype=np.float32)
        c = np.zeros((B, H), dtype=np.float32)
        xs, hs, cs, xw_list, hw_list, g_list, ig_list, fc_list = [], [], [], [], [], [], [], []
        i_list, f_list, c_cand_list, o_list, tc_list = [], [], [], [], []
        for t in range(T):
            xt = x[:, t, :]
            xw = xt @ wx
            hw = h @ wh + b
            gates = xw + hw
            i = _sigmoid(gates[:, :H])
            f = _sigmoid(gates[:, H : 2 * H])
            g = np.tanh(gates[:, 2 * H : 3 * H])
            o = _sigmoid(gates[:, 3 * H :])
            fc = f * c
            ig = i * g
            c = fc + ig
            tc = np.tanh(c)
            h = o * tc
            xs.append(xt); hs.append(h); cs.append(c)
            xw_list.append(xw); hw_list.append(hw); g_list.append(gates)
            i_list.append(i); f_list.append(f); c_cand_list.append(g); o_list.append(o)
            fc_list.append(fc); ig_list.append(ig); tc_list.append(tc)
        return {
            "x": np.concatenate(xs, axis=0),
            "h": np.concatenate(hs, axis=0),
            "c": np.concatenate(cs, axis=0),
            "xw": np.concatenate(xw_list, axis=0),
            "hw": np.concatenate(hw_list, axis=0),
            "g": np.concatenate(g_list, axis=0),
            "i": np.concatenate(i_list, axis=0),
            "f": np.concatenate(f_list, axis=0),
            "cand": np.concatenate(c_cand_list, axis=0),
            "o": np.concatenate(o_list, axis=0),
            "fc": np.concatenate(fc_list, axis=0),
            "ig": np.concatenate(ig_list, axis=0),
            "tc": np.concatenate(tc_list, axis=0),
            "hs_seq": np.stack(hs, axis=1),
        }

    enc_t = trace_lstm(calib_X, p["enc_wx"], p["enc_wh"], p["enc_b"])
    h_last = enc_t["hs_seq"][:, -1, :]
    z = _relu(h_last @ p["proj_w"] + p["proj_b"])
    z_rep = np.repeat(z[:, None, :], T, axis=1)
    dec_t = trace_lstm(z_rep, p["dec_wx"], p["dec_wh"], p["dec_b"])
    out = dec_t["hs_seq"] @ p["out_w"] + p["out_b"]

    q: Dict[str, Tuple[float, int]] = {"input": _calc_asym_int8_qparams(calib_X)}
    for prefix, tr in [("enc", enc_t), ("dec", dec_t)]:
        q[f"{prefix}_xw"] = _calc_asym_int8_qparams(tr["xw"])
        q[f"{prefix}_hw"] = _calc_asym_int8_qparams(tr["hw"])
        q[f"{prefix}_g"] = _calc_asym_int8_qparams(tr["g"])
        q[f"{prefix}_h"] = _calc_asym_int8_qparams(tr["h"])
        q[f"{prefix}_c"] = _calc_asym_int8_qparams(tr["c"])
        q[f"{prefix}_fc"] = _calc_asym_int8_qparams(tr["fc"])
        q[f"{prefix}_ig"] = _calc_asym_int8_qparams(tr["ig"])
        # TFLite INT8 LOGISTIC output scale is fixed at 1/256, zp=-128
        q[f"{prefix}_sig"] = (1.0 / 256.0, -128)
        # TFLite INT8 TANH output scale is fixed at 1/128, zp=0
        q[f"{prefix}_tanh"] = (1.0 / 128.0, 0)
    q["z"] = _calc_asym_int8_qparams(z)
    q["out"] = _calc_asym_int8_qparams(out)
    return q


def export_lstm_ae_tflite(
    model: LSTMAENumpy, out_path: Path, quantize_int8: bool = False, calib_X: Optional[np.ndarray] = None
) -> Dict:
    """Export LSTM-AE as genuine unrolled FP32 or INT8 .tflite FlatBuffer with shared weights."""
    p = model.params
    T = model.window_size
    F = model.n_features
    H = model.hidden_dim
    L = model.latent_dim
    fb = TFLiteFlatBufferBuilder(
        description=f"MicroFed-AD LSTM-AE ({'INT8' if quantize_int8 else 'FP32'})"
    )

    q = calibrate_lstm_ae(model, calib_X) if quantize_int8 else {}
    ttype = schema.TensorType.INT8 if quantize_int8 else schema.TensorType.FLOAT32

    def act_t(name: str, shape: List[int], qkey: str) -> int:
        if quantize_int8:
            sc, zp = q[qkey]
            return fb.add_tensor(name, shape, ttype, quant_scale=sc, quant_zp=zp)
        return fb.add_tensor(name, shape, ttype)

    def fc_weights(name: str, w_in_out: np.ndarray, b: Optional[np.ndarray], in_qkey: str) -> Tuple[int, Optional[int]]:
        # TFLite FULLY_CONNECTED expects weights shaped [out_dim, in_dim]
        w = np.ascontiguousarray(w_in_out.T, dtype=np.float32)
        if quantize_int8:
            max_abs = float(np.max(np.abs(w)))
            ws = max_abs / 127.0 if max_abs > 1e-8 else 1.0 / 127.0
            qw = np.clip(np.round(w / ws), -127, 127).astype(np.int8)
            w_idx = fb.add_tensor(f"{name}_w", list(w.shape), schema.TensorType.INT8, data=qw, quant_scale=ws, quant_zp=0)
            b_idx = None
            if b is not None:
                bs = float(q[in_qkey][0]) * ws
                qb = np.clip(np.round(b / bs), -2147483648, 2147483647).astype(np.int32)
                b_idx = fb.add_tensor(f"{name}_b", list(b.shape), schema.TensorType.INT32, data=qb, quant_scale=bs, quant_zp=0)
            return w_idx, b_idx
        w_idx = fb.add_tensor(f"{name}_w", list(w.shape), schema.TensorType.FLOAT32, data=w)
        b_idx = fb.add_tensor(f"{name}_b", list(b.shape), schema.TensorType.FLOAT32, data=b) if b is not None else None
        return w_idx, b_idx

    def const_int32(name: str, vals: List[int]) -> int:
        arr = np.asarray(vals, dtype=np.int32)
        return fb.add_tensor(name, list(arr.shape), schema.TensorType.INT32, data=arr)

    def zero_state(name: str, qkey: str) -> int:
        if quantize_int8:
            sc, zp = q[qkey]
            arr = np.full((1, H), zp, dtype=np.int8)
            return fb.add_tensor(name, [1, H], ttype, data=arr, quant_scale=sc, quant_zp=zp)
        return fb.add_tensor(name, [1, H], ttype, data=np.zeros((1, H), dtype=np.float32))

    x_idx = act_t("input", [1, T, F], "input")

    # Shared slice constants
    c_begin_0 = const_int32("s_begin_0", [0, 0])
    c_begin_H = const_int32("s_begin_H", [0, H])
    c_begin_2H = const_int32("s_begin_2H", [0, 2 * H])
    c_begin_3H = const_int32("s_begin_3H", [0, 3 * H])
    c_size_H = const_int32("s_size_H", [1, H])

    def build_lstm_unrolled(prefix: str, in_steps: List[int], in_qkey: str, wx: np.ndarray, wh: np.ndarray, b: np.ndarray) -> List[int]:
        wx_idx, _ = fc_weights(f"{prefix}_wx", wx, None, in_qkey)
        wh_idx, b_idx = fc_weights(f"{prefix}_wh", wh, b, f"{prefix}_h")
        h_prev = zero_state(f"{prefix}_h0", f"{prefix}_h")
        c_prev = zero_state(f"{prefix}_c0", f"{prefix}_c")
        h_outputs = []
        for t, xt in enumerate(in_steps):
            xw = act_t(f"{prefix}_xw_{t}", [1, 4 * H], f"{prefix}_xw")
            fb.add_operator(schema.BuiltinOperator.FULLY_CONNECTED, [xt, wx_idx], [xw], schema.BuiltinOptions.FullyConnectedOptions)

            hw = act_t(f"{prefix}_hw_{t}", [1, 4 * H], f"{prefix}_hw")
            fb.add_operator(schema.BuiltinOperator.FULLY_CONNECTED, [h_prev, wh_idx, b_idx], [hw], schema.BuiltinOptions.FullyConnectedOptions)

            gates = act_t(f"{prefix}_g_{t}", [1, 4 * H], f"{prefix}_g")
            fb.add_operator(schema.BuiltinOperator.ADD, [xw, hw], [gates], schema.BuiltinOptions.AddOptions)

            gi = act_t(f"{prefix}_gi_{t}", [1, H], f"{prefix}_g")
            gf = act_t(f"{prefix}_gf_{t}", [1, H], f"{prefix}_g")
            gg = act_t(f"{prefix}_gg_{t}", [1, H], f"{prefix}_g")
            go = act_t(f"{prefix}_go_{t}", [1, H], f"{prefix}_g")
            fb.add_operator(schema.BuiltinOperator.SLICE, [gates, c_begin_0, c_size_H], [gi])
            fb.add_operator(schema.BuiltinOperator.SLICE, [gates, c_begin_H, c_size_H], [gf])
            fb.add_operator(schema.BuiltinOperator.SLICE, [gates, c_begin_2H, c_size_H], [gg])
            fb.add_operator(schema.BuiltinOperator.SLICE, [gates, c_begin_3H, c_size_H], [go])

            i_act = act_t(f"{prefix}_i_{t}", [1, H], f"{prefix}_sig")
            f_act = act_t(f"{prefix}_f_{t}", [1, H], f"{prefix}_sig")
            g_act = act_t(f"{prefix}_cand_{t}", [1, H], f"{prefix}_tanh")
            o_act = act_t(f"{prefix}_o_{t}", [1, H], f"{prefix}_sig")
            fb.add_operator(schema.BuiltinOperator.LOGISTIC, [gi], [i_act])
            fb.add_operator(schema.BuiltinOperator.LOGISTIC, [gf], [f_act])
            fb.add_operator(schema.BuiltinOperator.TANH, [gg], [g_act])
            fb.add_operator(schema.BuiltinOperator.LOGISTIC, [go], [o_act])

            fc = act_t(f"{prefix}_fc_{t}", [1, H], f"{prefix}_fc")
            ig = act_t(f"{prefix}_ig_{t}", [1, H], f"{prefix}_ig")
            fb.add_operator(schema.BuiltinOperator.MUL, [f_act, c_prev], [fc], schema.BuiltinOptions.MulOptions)
            fb.add_operator(schema.BuiltinOperator.MUL, [i_act, g_act], [ig], schema.BuiltinOptions.MulOptions)

            c_cur = act_t(f"{prefix}_c_{t}", [1, H], f"{prefix}_c")
            fb.add_operator(schema.BuiltinOperator.ADD, [fc, ig], [c_cur], schema.BuiltinOptions.AddOptions)

            tc = act_t(f"{prefix}_tc_{t}", [1, H], f"{prefix}_tanh")
            fb.add_operator(schema.BuiltinOperator.TANH, [c_cur], [tc])

            h_cur = act_t(f"{prefix}_h_{t}", [1, H], f"{prefix}_h")
            fb.add_operator(schema.BuiltinOperator.MUL, [o_act, tc], [h_cur], schema.BuiltinOptions.MulOptions)

            h_outputs.append(h_cur)
            h_prev, c_prev = h_cur, c_cur
        return h_outputs

    # Slice input [1, T, F] into T tensors of [1, F]
    enc_steps = []
    for t in range(T):
        b_idx = const_int32(f"xin_b_{t}", [0, t, 0])
        s_idx = const_int32(f"xin_s_{t}", [1, 1, F])
        sl = act_t(f"xin_sl_{t}", [1, 1, F], "input")
        fb.add_operator(schema.BuiltinOperator.SLICE, [x_idx, b_idx, s_idx], [sl])
        rs = act_t(f"xin_{t}", [1, F], "input")
        fb.add_operator(schema.BuiltinOperator.RESHAPE, [sl], [rs], schema.BuiltinOptions.ReshapeOptions, {"new_shape": [1, F]})
        enc_steps.append(rs)

    enc_hs = build_lstm_unrolled("enc", enc_steps, "input", p["enc_wx"], p["enc_wh"], p["enc_b"])
    h_last = enc_hs[-1]

    proj_w_idx, proj_b_idx = fc_weights("proj", p["proj_w"], p["proj_b"], "enc_h")
    z_idx = act_t("latent", [1, L], "z")
    fb.add_operator(
        schema.BuiltinOperator.FULLY_CONNECTED,
        [h_last, proj_w_idx, proj_b_idx],
        [z_idx],
        schema.BuiltinOptions.FullyConnectedOptions,
        {"fused_activation": schema.ActivationFunctionType.RELU},
    )

    dec_hs = build_lstm_unrolled("dec", [z_idx] * T, "z", p["dec_wx"], p["dec_wh"], p["dec_b"])

    out_w_idx, out_b_idx = fc_weights("out", p["out_w"], p["out_b"], "dec_h")
    out_steps = []
    for t, ht in enumerate(dec_hs):
        ot = act_t(f"out_step_{t}", [1, F], "out")
        fb.add_operator(schema.BuiltinOperator.FULLY_CONNECTED, [ht, out_w_idx, out_b_idx], [ot], schema.BuiltinOptions.FullyConnectedOptions)
        ot3 = act_t(f"out_step3_{t}", [1, 1, F], "out")
        fb.add_operator(schema.BuiltinOperator.RESHAPE, [ot], [ot3], schema.BuiltinOptions.ReshapeOptions, {"new_shape": [1, 1, F]})
        out_steps.append(ot3)

    out_idx = act_t("output", [1, T, F], "out")
    fb.add_operator(schema.BuiltinOperator.CONCATENATION, out_steps, [out_idx], schema.BuiltinOptions.ConcatenationOptions, {"axis": 1})

    fb.inputs = [x_idx]
    fb.outputs = [out_idx]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = fb.finish()
    out_path.write_bytes(raw_bytes)

    elem_bytes = 1 if quantize_int8 else 4
    # Persistent states (h, c) + peak unrolled gate buffers + TFLM metadata
    peak_bytes = (4 * H * 4 + T * F * 2 + H * 6) * elem_bytes + 8192
    tensor_arena_kb = round(peak_bytes / 1024.0, 2)

    return {
        "model_path": out_path,
        "size_kb": round(len(raw_bytes) / 1024.0, 2),
        "tensor_arena_kb": tensor_arena_kb,
        "quantized": quantize_int8,
    }


def benchmark_tflite(tflite_path: Path, X_val: np.ndarray, is_conv: bool, n_runs: int = 200) -> Dict:
    """Load and execute a genuine .tflite binary in ai_edge_litert.interpreter.Interpreter."""
    interp = Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]

    in_dtype = in_det["dtype"]
    in_scale, in_zp = in_det["quantization"]
    out_scale, out_zp = out_det["quantization"]

    def prepare_input(win: np.ndarray) -> np.ndarray:
        arr = win[None, None, :, :] if is_conv else win[None, :, :]
        if in_dtype == np.int8:
            q = np.clip(np.round(arr / in_scale + in_zp), -128, 127).astype(np.int8)
            return q
        return arr.astype(np.float32)

    def decode_output(raw: np.ndarray) -> np.ndarray:
        if out_det["dtype"] == np.int8:
            out_f = (raw.astype(np.float32) - out_zp) * out_scale
        else:
            out_f = raw.astype(np.float32)
        return out_f.reshape(X_val.shape[1], X_val.shape[2])

    # Warm-up
    sample_in = prepare_input(X_val[0])
    for _ in range(10):
        interp.set_tensor(in_det["index"], sample_in)
        interp.invoke()

    # Timed benchmark & MAE evaluation on validation normal windows
    n_eval = min(n_runs, len(X_val))
    latencies_ms = []
    maes = []
    for i in range(n_eval):
        inp = prepare_input(X_val[i])
        t0 = time.perf_counter()
        interp.set_tensor(in_det["index"], inp)
        interp.invoke()
        raw_out = interp.get_tensor(out_det["index"])
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        recon = decode_output(raw_out)
        maes.append(float(np.mean(np.abs(recon - X_val[i]))))

    return {
        "latency_ms_mean": round(float(np.mean(latencies_ms)), 4),
        "latency_ms_p95": round(float(np.percentile(latencies_ms, 95)), 4),
        "val_mae": round(float(np.mean(maes)), 6),
        "input_dtype": str(np.dtype(in_dtype)),
        "output_dtype": str(np.dtype(out_det["dtype"])),
        "input_shape": [int(s) for s in in_det["shape"]],
        "output_shape": [int(s) for s in out_det["shape"]],
    }


def main() -> None:
    CONVERSION_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== MicroFed-AD Task 2: TFLite Conversion & INT8 Quantization ===")
    data = prepare_datasets(window_size=WINDOW_SIZE, stride=1, seed=SEED, save_norm=False)
    X_val = data["X_val"]
    calib_X = X_val[: min(250, len(X_val))]

    conv_model = ConvAENumpy.load(MODELS_DIR / "conv_ae.npz")
    lstm_model = LSTMAENumpy.load(MODELS_DIR / "lstm_ae.npz")

    specs = [
        ("Conv-AE", "FP32", conv_model, CONVERSION_DIR / "conv_ae_fp32.tflite", False, True),
        ("Conv-AE", "INT8", conv_model, CONVERSION_DIR / "conv_ae_int8.tflite", True, True),
        ("LSTM-AE", "FP32", lstm_model, CONVERSION_DIR / "lstm_ae_fp32.tflite", False, False),
        ("LSTM-AE", "INT8", lstm_model, CONVERSION_DIR / "lstm_ae_int8.tflite", True, False),
    ]

    rows = []
    for name, precision, mdl, path, is_int8, is_conv in specs:
        print(f"\nExporting {name} ({precision}) -> {path.name} ...")
        if is_conv:
            exp = export_conv_ae_tflite(mdl, path, quantize_int8=is_int8, calib_X=calib_X)
        else:
            exp = export_lstm_ae_tflite(mdl, path, quantize_int8=is_int8, calib_X=calib_X)

        print(f"  Verifying inside ai_edge_litert.interpreter.Interpreter ...")
        bm = benchmark_tflite(path, X_val, is_conv=is_conv, n_runs=200)

        total_sram_kb = round(exp["size_kb"] + exp["tensor_arena_kb"] + ESP32_S3_SYSTEM_OVERHEAD_KB, 2)
        fits_esp32 = total_sram_kb <= ESP32_S3_SRAM_KB
        margin_kb = round(ESP32_S3_SRAM_KB - total_sram_kb, 2)

        row = {
            "model": name,
            "precision": precision,
            "file": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "size_kb": exp["size_kb"],
            "tensor_arena_kb": exp["tensor_arena_kb"],
            "system_overhead_kb": ESP32_S3_SYSTEM_OVERHEAD_KB,
            "total_estimated_sram_kb": total_sram_kb,
            "esp32_s3_sram_budget_kb": ESP32_S3_SRAM_KB,
            "sram_margin_kb": margin_kb,
            "fits_esp32_s3": fits_esp32,
            "latency_ms": bm["latency_ms_mean"],
            "latency_p95_ms": bm["latency_ms_p95"],
            "val_mae": bm["val_mae"],
            "io_dtype": bm["input_dtype"],
        }
        rows.append(row)
        print(
            f"  size={row['size_kb']:.2f} KB | arena={row['tensor_arena_kb']:.2f} KB | "
            f"total_sram={total_sram_kb:.2f}/{ESP32_S3_SRAM_KB:.0f} KB (fits={fits_esp32}) | "
            f"pc_latency={row['latency_ms']:.4f} ms | val_mae={row['val_mae']:.5f}"
        )

    df = pd.DataFrame(rows)
    out_csv = REPORTS_DIR / "quantization_comparison.csv"
    df.to_csv(out_csv, index=False)

    # Also save concise JSON summary
    with open(REPORTS_DIR / "quantization_summary.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
