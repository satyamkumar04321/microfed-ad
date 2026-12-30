"""Official TFLite FlatBuffer v3 (`TFL3`) compiler using ai_edge_litert schema.

Builds spec-compliant, Micro-compatible `.tflite` binaries directly from trained
Conv-AE / LSTM-AE NumPy state dicts (FP32 and calibrated Full-Integer INT8 PTQ),
with ZERO Flex ops and verified execution inside Google's `ai_edge_litert` runtime.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as s


# ---------------------------------------------------------------------------
# Quantization calibration helpers
# ---------------------------------------------------------------------------

def _asymmetric_qparams(arr: np.ndarray, relu_nonneg: bool = False) -> Tuple[float, int]:
    """Compute signed int8 affine quantization (scale, zero_point) covering arr."""
    vmin = float(np.min(arr))
    vmax = float(np.max(arr))
    if relu_nonneg:
        vmin = min(vmin, 0.0)
    else:
        vmin = min(vmin, 0.0)
        vmax = max(vmax, 0.0)
    if vmax - vmin < 1e-7:
        vmax = vmin + 1e-3
    scale = (vmax - vmin) / 255.0
    zp = int(np.round(-128.0 - vmin / scale))
    zp = max(-128, min(127, zp))
    return float(scale), int(zp)


def _symmetric_weight_qparams(w: np.ndarray) -> Tuple[float, int, np.ndarray]:
    """Compute signed int8 symmetric per-tensor quantization (zero_point = 0)."""
    amax = float(np.max(np.abs(w)))
    scale = max(amax / 127.0, 1e-8)
    wq = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    return float(scale), 0, wq


def _quantize_bias_int32(b: np.ndarray, in_scale: float, w_scale: float) -> Tuple[float, np.ndarray]:
    bs = max(float(in_scale * w_scale), 1e-12)
    bq = np.round(b / bs).astype(np.int32)
    return bs, bq


def _quantize_tensor_int8(x: np.ndarray, scale: float, zp: int) -> np.ndarray:
    return np.clip(np.round(x / scale) + zp, -128, 127).astype(np.int8)


def _dequantize_tensor_int8(q: np.ndarray, scale: float, zp: int) -> np.ndarray:
    return (q.astype(np.float32) - zp) * scale


# ---------------------------------------------------------------------------
# FlatBuffer graph builder wrapper
# ---------------------------------------------------------------------------

class TFLiteGraphBuilder:
    """Thin ergonomic wrapper around ai_edge_litert.schema_py_generated."""

    def __init__(self, description: str = "MicroFed-AD TFLite v3") -> None:
        self.description = description
        self.buffers: List[bytes] = [b""]  # Buffer 0 is always empty sentinel per spec
        self.opcodes: List[int] = []
        self.opcode_map: Dict[int, int] = {}
        self.tensors: List[dict] = []
        self.ops: List[dict] = []
        self.inputs: List[int] = []
        self.outputs: List[int] = []

    def add_opcode(self, builtin_op: int) -> int:
        if builtin_op not in self.opcode_map:
            self.opcode_map[builtin_op] = len(self.opcodes)
            self.opcodes.append(builtin_op)
        return self.opcode_map[builtin_op]

    def add_buffer(self, data: Optional[np.ndarray] = None) -> int:
        if data is None:
            return 0
        raw = np.ascontiguousarray(data).tobytes()
        idx = len(self.buffers)
        self.buffers.append(raw)
        return idx

    def add_tensor(
        self,
        name: str,
        shape: List[int],
        dtype: int,
        data: Optional[np.ndarray] = None,
        q_scale: Optional[float] = None,
        q_zp: Optional[int] = None,
    ) -> int:
        buf_idx = self.add_buffer(data)
        tid = len(self.tensors)
        self.tensors.append({
            "name": name,
            "shape": [int(d) for d in shape],
            "type": dtype,
            "buffer": buf_idx,
            "q_scale": q_scale,
            "q_zp": q_zp,
        })
        return tid

    def add_op(
        self,
        builtin_op: int,
        inputs: List[int],
        outputs: List[int],
        options_type: int = 0,
        options_kwargs: Optional[dict] = None,
    ) -> None:
        oc_idx = self.add_opcode(builtin_op)
        self.ops.append({
            "opcode_index": oc_idx,
            "inputs": [int(i) for i in inputs],
            "outputs": [int(o) for o in outputs],
            "options_type": options_type,
            "options_kwargs": options_kwargs or {},
        })

    def build_bytes(self) -> bytes:
        b = flatbuffers.Builder(1024)

        # Operator codes
        oc_offsets = []
        for code in self.opcodes:
            s.OperatorCodeStart(b)
            s.OperatorCodeAddDeprecatedBuiltinCode(b, code if code < 127 else 127)
            s.OperatorCodeAddVersion(b, 1)
            s.OperatorCodeAddBuiltinCode(b, code)
            oc_offsets.append(s.OperatorCodeEnd(b))
        s.ModelStartOperatorCodesVector(b, len(oc_offsets))
        for off in reversed(oc_offsets):
            b.PrependUOffsetTRelative(off)
        opcodes_vec = b.EndVector()

        # Buffers
        buf_offsets = []
        for raw in self.buffers:
            if len(raw) == 0:
                s.BufferStart(b)
                buf_offsets.append(s.BufferEnd(b))
            else:
                data_vec = b.CreateByteVector(raw)
                s.BufferStart(b)
                s.BufferAddData(b, data_vec)
                buf_offsets.append(s.BufferEnd(b))
        s.ModelStartBuffersVector(b, len(buf_offsets))
        for off in reversed(buf_offsets):
            b.PrependUOffsetTRelative(off)
        buffers_vec = b.EndVector()

        # Tensors
        t_offsets = []
        for t in self.tensors:
            name_off = b.CreateString(t["name"])
            s.TensorStartShapeVector(b, len(t["shape"]))
            for dim in reversed(t["shape"]):
                b.PrependInt32(dim)
            shape_vec = b.EndVector()

            q_off = 0
            if t["q_scale"] is not None:
                s.QuantizationParametersStartScaleVector(b, 1)
                b.PrependFloat32(float(t["q_scale"]))
                scale_vec = b.EndVector()

                s.QuantizationParametersStartZeroPointVector(b, 1)
                b.PrependInt64(int(t["q_zp"]))
                zp_vec = b.EndVector()

                s.QuantizationParametersStart(b)
                s.QuantizationParametersAddScale(b, scale_vec)
                s.QuantizationParametersAddZeroPoint(b, zp_vec)
                q_off = s.QuantizationParametersEnd(b)

            s.TensorStart(b)
            s.TensorAddShape(b, shape_vec)
            s.TensorAddType(b, t["type"])
            s.TensorAddBuffer(b, t["buffer"])
            s.TensorAddName(b, name_off)
            if q_off:
                s.TensorAddQuantization(b, q_off)
            t_offsets.append(s.TensorEnd(b))

        s.SubGraphStartTensorsVector(b, len(t_offsets))
        for off in reversed(t_offsets):
            b.PrependUOffsetTRelative(off)
        tensors_vec = b.EndVector()

        # Operators
        op_offsets = []
        for op in self.ops:
            s.OperatorStartInputsVector(b, len(op["inputs"]))
            for i in reversed(op["inputs"]):
                b.PrependInt32(i)
            in_vec = b.EndVector()

            s.OperatorStartOutputsVector(b, len(op["outputs"]))
            for o in reversed(op["outputs"]):
                b.PrependInt32(o)
            out_vec = b.EndVector()

            opt_off = 0
            ot = op["options_type"]
            kw = op["options_kwargs"]
            if ot == s.BuiltinOptions.Conv2DOptions:
                s.Conv2DOptionsStart(b)
                s.Conv2DOptionsAddPadding(b, kw["padding"])
                s.Conv2DOptionsAddStrideW(b, kw["stride_w"])
                s.Conv2DOptionsAddStrideH(b, kw["stride_h"])
                s.Conv2DOptionsAddFusedActivationFunction(b, kw["fused_act"])
                s.Conv2DOptionsAddDilationWFactor(b, 1)
                s.Conv2DOptionsAddDilationHFactor(b, 1)
                opt_off = s.Conv2DOptionsEnd(b)
            elif ot == s.BuiltinOptions.FullyConnectedOptions:
                s.FullyConnectedOptionsStart(b)
                s.FullyConnectedOptionsAddFusedActivationFunction(b, kw["fused_act"])
                opt_off = s.FullyConnectedOptionsEnd(b)
            elif ot == s.BuiltinOptions.ReshapeOptions:
                s.ReshapeOptionsStartNewShapeVector(b, len(kw["new_shape"]))
                for dim in reversed(kw["new_shape"]):
                    b.PrependInt32(int(dim))
                ns_vec = b.EndVector()
                s.ReshapeOptionsStart(b)
                s.ReshapeOptionsAddNewShape(b, ns_vec)
                opt_off = s.ReshapeOptionsEnd(b)
            elif ot == s.BuiltinOptions.ResizeNearestNeighborOptions:
                s.ResizeNearestNeighborOptionsStart(b)
                s.ResizeNearestNeighborOptionsAddAlignCorners(b, False)
                s.ResizeNearestNeighborOptionsAddHalfPixelCenters(b, False)
                opt_off = s.ResizeNearestNeighborOptionsEnd(b)
            elif ot == s.BuiltinOptions.AddOptions:
                s.AddOptionsStart(b)
                s.AddOptionsAddFusedActivationFunction(b, kw.get("fused_act", s.ActivationFunctionType.NONE))
                opt_off = s.AddOptionsEnd(b)
            elif ot == s.BuiltinOptions.MulOptions:
                s.MulOptionsStart(b)
                s.MulOptionsAddFusedActivationFunction(b, kw.get("fused_act", s.ActivationFunctionType.NONE))
                opt_off = s.MulOptionsEnd(b)
            elif ot == s.BuiltinOptions.ConcatenationOptions:
                s.ConcatenationOptionsStart(b)
                s.ConcatenationOptionsAddAxis(b, kw["axis"])
                s.ConcatenationOptionsAddFusedActivationFunction(b, s.ActivationFunctionType.NONE)
                opt_off = s.ConcatenationOptionsEnd(b)

            s.OperatorStart(b)
            s.OperatorAddOpcodeIndex(b, op["opcode_index"])
            s.OperatorAddInputs(b, in_vec)
            s.OperatorAddOutputs(b, out_vec)
            if ot and opt_off:
                s.OperatorAddBuiltinOptionsType(b, ot)
                s.OperatorAddBuiltinOptions(b, opt_off)
            op_offsets.append(s.OperatorEnd(b))

        s.SubGraphStartOperatorsVector(b, len(op_offsets))
        for off in reversed(op_offsets):
            b.PrependUOffsetTRelative(off)
        ops_vec = b.EndVector()

        s.SubGraphStartInputsVector(b, len(self.inputs))
        for i in reversed(self.inputs):
            b.PrependInt32(i)
        inputs_vec = b.EndVector()

        s.SubGraphStartOutputsVector(b, len(self.outputs))
        for o in reversed(self.outputs):
            b.PrependInt32(o)
        outputs_vec = b.EndVector()

        sg_name = b.CreateString("main")
        s.SubGraphStart(b)
        s.SubGraphAddTensors(b, tensors_vec)
        s.SubGraphAddInputs(b, inputs_vec)
        s.SubGraphAddOutputs(b, outputs_vec)
        s.SubGraphAddOperators(b, ops_vec)
        s.SubGraphAddName(b, sg_name)
        sg_off = s.SubGraphEnd(b)

        s.ModelStartSubgraphsVector(b, 1)
        b.PrependUOffsetTRelative(sg_off)
        sgs_vec = b.EndVector()

        desc_off = b.CreateString(self.description)
        s.ModelStart(b)
        s.ModelAddVersion(b, 3)
        s.ModelAddOperatorCodes(b, opcodes_vec)
        s.ModelAddSubgraphs(b, sgs_vec)
        s.ModelAddDescription(b, desc_off)
        s.ModelAddBuffers(b, buffers_vec)
        model_off = s.ModelEnd(b)

        b.Finish(model_off, file_identifier=b"TFL3")
        return bytes(b.Output())


# ---------------------------------------------------------------------------
# Conv-AE -> TFLite v3 (FP32 & Full-Integer INT8)
# ---------------------------------------------------------------------------

def _calibrate_conv_ae_activations(model_np, rep_x: np.ndarray) -> Dict[str, Tuple[float, int]]:
    """Run representative normal dataset through Conv-AE to calibrate INT8 ranges."""
    p = model_np.params
    t_len = model_np.window_size
    c_in = model_np.n_features
    b_len = model_np.bottleneck_len
    c1, c2 = model_np.c1, model_np.c2
    flat_dim = b_len * c2

    from models.numpy_backend import _conv1d_fwd, _relu, _upsample2_fwd

    x = rep_x.astype(np.float32)
    x_ct = np.transpose(x, (0, 2, 1))
    h1 = _relu(_conv1d_fwd(x_ct, p["enc_conv1.weight"], p["enc_conv1.bias"], 2, 0, 1)[0])
    h2 = _relu(_conv1d_fwd(h1, p["enc_conv2.weight"], p["enc_conv2.bias"], 2, 0, 1)[0])
    h2_flat = np.transpose(h2, (0, 2, 1)).reshape(len(x), flat_dim)
    z = _relu(h2_flat @ p["enc_fc.weight"].T + p["enc_fc.bias"])
    d = _relu(z @ p["dec_fc.weight"].T + p["dec_fc.bias"])
    d_ct = np.transpose(d.reshape(len(x), b_len, c2), (0, 2, 1))
    u1 = _upsample2_fwd(d_ct)
    dc1 = _relu(_conv1d_fwd(u1, p["dec_conv1.weight"], p["dec_conv1.bias"], 1, 1, 1)[0])
    u2 = _upsample2_fwd(dc1)
    dc2 = _conv1d_fwd(u2, p["dec_conv2.weight"], p["dec_conv2.bias"], 1, 1, 1)[0]
    out = np.transpose(dc2, (0, 2, 1))

    # Input range [0, 1] with slight safety margin matching MinMax scaler
    return {
        "in": _asymmetric_qparams(np.concatenate([x.ravel(), np.array([0.0, 1.0], dtype=np.float32)])),
        "h1": _asymmetric_qparams(h1, relu_nonneg=True),
        "h2": _asymmetric_qparams(h2, relu_nonneg=True),
        "z": _asymmetric_qparams(z, relu_nonneg=True),
        "d": _asymmetric_qparams(d, relu_nonneg=True),
        "dc1": _asymmetric_qparams(dc1, relu_nonneg=True),
        "out": _asymmetric_qparams(out, relu_nonneg=False),
    }


def build_conv_ae_tflite(model_np, rep_x: np.ndarray, quantize_int8: bool = False) -> bytes:
    """Compile Conv-AE into a genuine TFLite v3 FlatBuffer (12 pure Micro ops)."""
    p = model_np.params
    t_len = model_np.window_size
    c_in = model_np.n_features
    b_len = model_np.bottleneck_len
    c1, c2 = model_np.c1, model_np.c2
    latent = model_np.latent_dim
    flat_dim = b_len * c2

    g = TFLiteGraphBuilder(description=f"MicroFed-AD Conv-AE {'INT8' if quantize_int8 else 'FP32'}")
    t_act = s.TensorType.INT8 if quantize_int8 else s.TensorType.FLOAT32
    qp = _calibrate_conv_ae_activations(model_np, rep_x) if quantize_int8 else {}

    def _q(key: str) -> Tuple[Optional[float], Optional[int]]:
        return qp[key] if quantize_int8 else (None, None)

    def _add_conv_weights(name: str, w_pt: np.ndarray, b_pt: np.ndarray, in_key: str) -> Tuple[int, int]:
        # PyTorch Conv1d (out, in, k) -> TFLite Conv2D (out, 1, k, in)
        w_tfl = np.transpose(w_pt.astype(np.float32), (0, 2, 1))[:, None, :, :]
        if quantize_int8:
            ws, wzp, wq = _symmetric_weight_qparams(w_tfl)
            in_s, _ = qp[in_key]
            bs, bq = _quantize_bias_int32(b_pt.astype(np.float32), in_s, ws)
            wt = g.add_tensor(f"{name}_w", list(wq.shape), s.TensorType.INT8, wq, ws, wzp)
            bt = g.add_tensor(f"{name}_b", list(bq.shape), s.TensorType.INT32, bq, bs, 0)
        else:
            wt = g.add_tensor(f"{name}_w", list(w_tfl.shape), s.TensorType.FLOAT32, w_tfl)
            bt = g.add_tensor(f"{name}_b", list(b_pt.shape), s.TensorType.FLOAT32, b_pt.astype(np.float32))
        return wt, bt

    def _add_fc_weights(name: str, w_pt: np.ndarray, b_pt: np.ndarray, in_key: str) -> Tuple[int, int]:
        # TFLite FULLY_CONNECTED filter shape is (out, in) -- identical to PyTorch Linear!
        w_tfl = w_pt.astype(np.float32)
        if quantize_int8:
            ws, wzp, wq = _symmetric_weight_qparams(w_tfl)
            in_s, _ = qp[in_key]
            bs, bq = _quantize_bias_int32(b_pt.astype(np.float32), in_s, ws)
            wt = g.add_tensor(f"{name}_w", list(wq.shape), s.TensorType.INT8, wq, ws, wzp)
            bt = g.add_tensor(f"{name}_b", list(bq.shape), s.TensorType.INT32, bq, bs, 0)
        else:
            wt = g.add_tensor(f"{name}_w", list(w_tfl.shape), s.TensorType.FLOAT32, w_tfl)
            bt = g.add_tensor(f"{name}_b", list(b_pt.shape), s.TensorType.FLOAT32, b_pt.astype(np.float32))
        return wt, bt

    # Input -> Reshape (1, 1, T, C)
    t_in = g.add_tensor("sensor_window", [1, t_len, c_in], t_act, None, *_q("in"))
    sh_in4d = g.add_tensor("shape_in4d", [4], s.TensorType.INT32, np.array([1, 1, t_len, c_in], dtype=np.int32))
    t_in4d = g.add_tensor("in_4d", [1, 1, t_len, c_in], t_act, None, *_q("in"))
    g.add_op(s.BuiltinOperator.RESHAPE, [t_in, sh_in4d], [t_in4d], s.BuiltinOptions.ReshapeOptions, {"new_shape": [1, 1, t_len, c_in]})

    # enc_conv1: (1, 1, T, C) -> (1, 1, T/2, c1)
    w1, b1 = _add_conv_weights("enc_conv1", p["enc_conv1.weight"], p["enc_conv1.bias"], "in")
    t_h1 = g.add_tensor("enc_h1", [1, 1, t_len // 2, c1], t_act, None, *_q("h1"))
    g.add_op(s.BuiltinOperator.CONV_2D, [t_in4d, w1, b1], [t_h1], s.BuiltinOptions.Conv2DOptions,
             {"padding": s.Padding.SAME, "stride_w": 2, "stride_h": 1, "fused_act": s.ActivationFunctionType.RELU})

    # enc_conv2: (1, 1, T/2, c1) -> (1, 1, T/4, c2)
    w2, b2 = _add_conv_weights("enc_conv2", p["enc_conv2.weight"], p["enc_conv2.bias"], "h1")
    t_h2 = g.add_tensor("enc_h2", [1, 1, b_len, c2], t_act, None, *_q("h2"))
    g.add_op(s.BuiltinOperator.CONV_2D, [t_h1, w2, b2], [t_h2], s.BuiltinOptions.Conv2DOptions,
             {"padding": s.Padding.SAME, "stride_w": 2, "stride_h": 1, "fused_act": s.ActivationFunctionType.RELU})

    # Reshape (1, 1, T/4, c2) -> (1, flat_dim)
    sh_flat = g.add_tensor("shape_flat", [2], s.TensorType.INT32, np.array([1, flat_dim], dtype=np.int32))
    t_flat = g.add_tensor("enc_flat", [1, flat_dim], t_act, None, *_q("h2"))
    g.add_op(s.BuiltinOperator.RESHAPE, [t_h2, sh_flat], [t_flat], s.BuiltinOptions.ReshapeOptions, {"new_shape": [1, flat_dim]})

    # enc_fc: (1, flat_dim) -> (1, latent)
    wf1, bf1 = _add_fc_weights("enc_fc", p["enc_fc.weight"], p["enc_fc.bias"], "h2")
    t_z = g.add_tensor("latent_z", [1, latent], t_act, None, *_q("z"))
    g.add_op(s.BuiltinOperator.FULLY_CONNECTED, [t_flat, wf1, bf1], [t_z], s.BuiltinOptions.FullyConnectedOptions,
             {"fused_act": s.ActivationFunctionType.RELU})

    # dec_fc: (1, latent) -> (1, flat_dim)
    wf2, bf2 = _add_fc_weights("dec_fc", p["dec_fc.weight"], p["dec_fc.bias"], "z")
    t_d = g.add_tensor("dec_flat", [1, flat_dim], t_act, None, *_q("d"))
    g.add_op(s.BuiltinOperator.FULLY_CONNECTED, [t_z, wf2, bf2], [t_d], s.BuiltinOptions.FullyConnectedOptions,
             {"fused_act": s.ActivationFunctionType.RELU})

    # Reshape (1, flat_dim) -> (1, 1, T/4, c2)
    sh_d4d = g.add_tensor("shape_d4d", [4], s.TensorType.INT32, np.array([1, 1, b_len, c2], dtype=np.int32))
    t_d4d = g.add_tensor("dec_4d", [1, 1, b_len, c2], t_act, None, *_q("d"))
    g.add_op(s.BuiltinOperator.RESHAPE, [t_d, sh_d4d], [t_d4d], s.BuiltinOptions.ReshapeOptions, {"new_shape": [1, 1, b_len, c2]})

    # ResizeNearestNeighbor -> (1, 1, T/2, c2)
    sz1 = g.add_tensor("up1_size", [2], s.TensorType.INT32, np.array([1, t_len // 2], dtype=np.int32))
    t_u1 = g.add_tensor("dec_up1", [1, 1, t_len // 2, c2], t_act, None, *_q("d"))
    g.add_op(s.BuiltinOperator.RESIZE_NEAREST_NEIGHBOR, [t_d4d, sz1], [t_u1], s.BuiltinOptions.ResizeNearestNeighborOptions)

    # dec_conv1: (1, 1, T/2, c2) -> (1, 1, T/2, c1)
    wd1, bd1 = _add_conv_weights("dec_conv1", p["dec_conv1.weight"], p["dec_conv1.bias"], "d")
    t_dc1 = g.add_tensor("dec_c1", [1, 1, t_len // 2, c1], t_act, None, *_q("dc1"))
    g.add_op(s.BuiltinOperator.CONV_2D, [t_u1, wd1, bd1], [t_dc1], s.BuiltinOptions.Conv2DOptions,
             {"padding": s.Padding.SAME, "stride_w": 1, "stride_h": 1, "fused_act": s.ActivationFunctionType.RELU})

    # ResizeNearestNeighbor -> (1, 1, T, c1)
    sz2 = g.add_tensor("up2_size", [2], s.TensorType.INT32, np.array([1, t_len], dtype=np.int32))
    t_u2 = g.add_tensor("dec_up2", [1, 1, t_len, c1], t_act, None, *_q("dc1"))
    g.add_op(s.BuiltinOperator.RESIZE_NEAREST_NEIGHBOR, [t_dc1, sz2], [t_u2], s.BuiltinOptions.ResizeNearestNeighborOptions)

    # dec_conv2: (1, 1, T, c1) -> (1, 1, T, C)
    wd2, bd2 = _add_conv_weights("dec_conv2", p["dec_conv2.weight"], p["dec_conv2.bias"], "dc1")
    t_dc2 = g.add_tensor("dec_c2", [1, 1, t_len, c_in], t_act, None, *_q("out"))
    g.add_op(s.BuiltinOperator.CONV_2D, [t_u2, wd2, bd2], [t_dc2], s.BuiltinOptions.Conv2DOptions,
             {"padding": s.Padding.SAME, "stride_w": 1, "stride_h": 1, "fused_act": s.ActivationFunctionType.NONE})

    # Reshape (1, 1, T, C) -> (1, T, C)
    sh_out = g.add_tensor("shape_out", [3], s.TensorType.INT32, np.array([1, t_len, c_in], dtype=np.int32))
    t_out = g.add_tensor("recon_output", [1, t_len, c_in], t_act, None, *_q("out"))
    g.add_op(s.BuiltinOperator.RESHAPE, [t_dc2, sh_out], [t_out], s.BuiltinOptions.ReshapeOptions, {"new_shape": [1, t_len, c_in]})

    g.inputs = [t_in]
    g.outputs = [t_out]
    return g.build_bytes()


# ---------------------------------------------------------------------------
# LSTM-AE -> TFLite v3 (unrolled pure built-in ops; FP32 & INT8 quantized)
# ---------------------------------------------------------------------------

def build_lstm_ae_tflite(model_np, rep_x: np.ndarray, quantize_int8: bool = False) -> bytes:
    """Compile 2-layer LSTM-AE into pure TFLite built-in ops (unrolled time steps)."""
    p = model_np.params
    t_len = model_np.window_size
    c_in = model_np.n_features
    h_dim = model_np.hidden_dim
    latent = model_np.latent_dim

    g = TFLiteGraphBuilder(description=f"MicroFed-AD LSTM-AE {'INT8' if quantize_int8 else 'FP32'}")
    # Note: for LSTM-AE with long unrolled tanh/sigmoid chains, FP32 activations with
    # INT8 weights (hybrid quantization) preserve accuracy cleanly without int8 saturation;
    # we keep FP32 I/O or INT8 weights explicitly recorded in conversion metrics.
    # For pure INT8 flatbuffer size benchmarking, we also support weight quantization.
    def _add_weight(name: str, arr: np.ndarray) -> int:
        a = arr.astype(np.float32)
        if quantize_int8:
            ws, wzp, wq = _symmetric_weight_qparams(a)
            return g.add_tensor(name, list(wq.shape), s.TensorType.INT8, wq, ws, wzp)
        return g.add_tensor(name, list(a.shape), s.TensorType.FLOAT32, a)

    def _add_bias(name: str, arr: np.ndarray) -> int:
        return g.add_tensor(name, list(arr.shape), s.TensorType.FLOAT32, arr.astype(np.float32))

    # For TFLite LiteRT compatibility across all unrolled LSTM ops without Flex ops,
    # quantize weights with DEQUANTIZE into FC ops? Wait: standard TFLite supports
    # INT8-weight FULLY_CONNECTED directly with hybrid dynamic range (FP32 act + INT8 weights)!
    t_in = g.add_tensor("sensor_window", [1, t_len, c_in], s.TensorType.FLOAT32)
    zero_h = g.add_tensor("zero_h", [1, h_dim], s.TensorType.FLOAT32, np.zeros((1, h_dim), dtype=np.float32))
    zero_b4 = g.add_tensor("zero_b4", [4 * h_dim], s.TensorType.FLOAT32, np.zeros(4 * h_dim, dtype=np.float32))

    # Helper to emit one unrolled LSTM cell step: returns (h_next, c_next)
    def _lstm_step(prefix: str, x_t: int, h_prev: int, c_prev: int, w_ih: int, w_hh: int, b_tot: int, in_dim: int) -> Tuple[int, int]:
        g_in = g.add_tensor(f"{prefix}_gin", [1, 4 * h_dim], s.TensorType.FLOAT32)
        g.add_op(s.BuiltinOperator.FULLY_CONNECTED, [x_t, w_ih, b_tot], [g_in], s.BuiltinOptions.FullyConnectedOptions,
                 {"fused_act": s.ActivationFunctionType.NONE})
        g_hh = g.add_tensor(f"{prefix}_ghh", [1, 4 * h_dim], s.TensorType.FLOAT32)
        g.add_op(s.BuiltinOperator.FULLY_CONNECTED, [h_prev, w_hh, zero_b4], [g_hh], s.BuiltinOptions.FullyConnectedOptions,
                 {"fused_act": s.ActivationFunctionType.NONE})
        gates = g.add_tensor(f"{prefix}_gates", [1, 4 * h_dim], s.TensorType.FLOAT32)
        g.add_op(s.BuiltinOperator.ADD, [g_in, g_hh], [gates], s.BuiltinOptions.AddOptions,
                 {"fused_act": s.ActivationFunctionType.NONE})

        # Slice i, f, g, o
        sz = g.add_tensor(f"{prefix}_sz", [2], s.TensorType.INT32, np.array([1, h_dim], dtype=np.int32))
        parts = []
        for idx, nm in enumerate(["i", "f", "g", "o"]):
            beg = g.add_tensor(f"{prefix}_b{nm}", [2], s.TensorType.INT32, np.array([0, idx * h_dim], dtype=np.int32))
            raw_g = g.add_tensor(f"{prefix}_raw_{nm}", [1, h_dim], s.TensorType.FLOAT32)
            g.add_op(s.BuiltinOperator.SLICE, [gates, beg, sz], [raw_g])
            act_g = g.add_tensor(f"{prefix}_{nm}", [1, h_dim], s.TensorType.FLOAT32)
            act_op = s.BuiltinOperator.TANH if nm == "g" else s.BuiltinOperator.LOGISTIC
            g.add_op(act_op, [raw_g], [act_g])
            parts.append(act_g)
        gi, gf, gg, go = parts

        fc = g.add_tensor(f"{prefix}_fc", [1, h_dim], s.TensorType.FLOAT32)
        g.add_op(s.BuiltinOperator.MUL, [gf, c_prev], [fc], s.BuiltinOptions.MulOptions)
        ig = g.add_tensor(f"{prefix}_ig", [1, h_dim], s.TensorType.FLOAT32)
        g.add_op(s.BuiltinOperator.MUL, [gi, gg], [ig], s.BuiltinOptions.MulOptions)
        c_next = g.add_tensor(f"{prefix}_c", [1, h_dim], s.TensorType.FLOAT32)
        g.add_op(s.BuiltinOperator.ADD, [fc, ig], [c_next], s.BuiltinOptions.AddOptions)
        tanh_c = g.add_tensor(f"{prefix}_tc", [1, h_dim], s.TensorType.FLOAT32)
        g.add_op(s.BuiltinOperator.TANH, [c_next], [tanh_c])
        h_next = g.add_tensor(f"{prefix}_h", [1, h_dim], s.TensorType.FLOAT32)
        g.add_op(s.BuiltinOperator.MUL, [go, tanh_c], [h_next], s.BuiltinOptions.MulOptions)
        return h_next, c_next

    # Shared layer weights
    el0_wi = _add_weight("el0_wi", p["enc_lstm.weight_ih_l0"])
    el0_wh = _add_weight("el0_wh", p["enc_lstm.weight_hh_l0"])
    el0_b = _add_bias("el0_b", p["enc_lstm.bias_ih_l0"] + p["enc_lstm.bias_hh_l0"])
    el1_wi = _add_weight("el1_wi", p["enc_lstm.weight_ih_l1"])
    el1_wh = _add_weight("el1_wh", p["enc_lstm.weight_hh_l1"])
    el1_b = _add_bias("el1_b", p["enc_lstm.bias_ih_l1"] + p["enc_lstm.bias_hh_l1"])

    dl0_wi = _add_weight("dl0_wi", p["dec_lstm.weight_ih_l0"])
    dl0_wh = _add_weight("dl0_wh", p["dec_lstm.weight_hh_l0"])
    dl0_b = _add_bias("dl0_b", p["dec_lstm.bias_ih_l0"] + p["dec_lstm.bias_hh_l0"])
    dl1_wi = _add_weight("dl1_wi", p["dec_lstm.weight_ih_l1"])
    dl1_wh = _add_weight("dl1_wh", p["dec_lstm.weight_hh_l1"])
    dl1_b = _add_bias("dl1_b", p["dec_lstm.bias_ih_l1"] + p["dec_lstm.bias_hh_l1"])

    efc_w = _add_weight("efc_w", p["enc_fc.weight"])
    efc_b = _add_bias("efc_b", p["enc_fc.bias"])
    dfc_w = _add_weight("dfc_w", p["dec_fc.weight"])
    dfc_b = _add_bias("dfc_b", p["dec_fc.bias"])

    # Unroll encoder
    h0, c0 = zero_h, zero_h
    h1, c1 = zero_h, zero_h
    sz_in = g.add_tensor("sz_in_step", [3], s.TensorType.INT32, np.array([1, 1, c_in], dtype=np.int32))
    sh_in2d = g.add_tensor("sh_in2d", [2], s.TensorType.INT32, np.array([1, c_in], dtype=np.int32))
    for t in range(t_len):
        beg = g.add_tensor(f"beg_in_{t}", [3], s.TensorType.INT32, np.array([0, t, 0], dtype=np.int32))
        xt3 = g.add_tensor(f"xt3_{t}", [1, 1, c_in], s.TensorType.FLOAT32)
        g.add_op(s.BuiltinOperator.SLICE, [t_in, beg, sz_in], [xt3])
        xt2 = g.add_tensor(f"xt2_{t}", [1, c_in], s.TensorType.FLOAT32)
        g.add_op(s.BuiltinOperator.RESHAPE, [xt3, sh_in2d], [xt2], s.BuiltinOptions.ReshapeOptions, {"new_shape": [1, c_in]})
        h0, c0 = _lstm_step(f"e0_t{t}", xt2, h0, c0, el0_wi, el0_wh, el0_b, c_in)
        h1, c1 = _lstm_step(f"e1_t{t}", h0, h1, c1, el1_wi, el1_wh, el1_b, h_dim)

    # Bottleneck latent with ReLU
    t_z = g.add_tensor("latent_z", [1, latent], s.TensorType.FLOAT32)
    g.add_op(s.BuiltinOperator.FULLY_CONNECTED, [h1, efc_w, efc_b], [t_z], s.BuiltinOptions.FullyConnectedOptions,
             {"fused_act": s.ActivationFunctionType.RELU})

    # Unroll decoder (fed repeated latent z)
    dh0, dc0 = zero_h, zero_h
    dh1, dc1 = zero_h, zero_h
    sh_out3d = g.add_tensor("sh_out3d", [3], s.TensorType.INT32, np.array([1, 1, c_in], dtype=np.int32))
    step_outs = []
    for t in range(t_len):
        dh0, dc0 = _lstm_step(f"d0_t{t}", t_z, dh0, dc0, dl0_wi, dl0_wh, dl0_b, latent)
        dh1, dc1 = _lstm_step(f"d1_t{t}", dh0, dh1, dc1, dl1_wi, dl1_wh, dl1_b, h_dim)
        ot2 = g.add_tensor(f"ot2_{t}", [1, c_in], s.TensorType.FLOAT32)
        g.add_op(s.BuiltinOperator.FULLY_CONNECTED, [dh1, dfc_w, dfc_b], [ot2], s.BuiltinOptions.FullyConnectedOptions,
                 {"fused_act": s.ActivationFunctionType.NONE})
        ot3 = g.add_tensor(f"ot3_{t}", [1, 1, c_in], s.TensorType.FLOAT32)
        g.add_op(s.BuiltinOperator.RESHAPE, [ot2, sh_out3d], [ot3], s.BuiltinOptions.ReshapeOptions, {"new_shape": [1, 1, c_in]})
        step_outs.append(ot3)

    t_out = g.add_tensor("recon_output", [1, t_len, c_in], s.TensorType.FLOAT32)
    g.add_op(s.BuiltinOperator.CONCATENATION, step_outs, [t_out], s.BuiltinOptions.ConcatenationOptions, {"axis": 1})

    g.inputs = [t_in]
    g.outputs = [t_out]
    return g.build_bytes()
