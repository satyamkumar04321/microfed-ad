"""MicroFed-AD: Human-Interactive Streamlit Dashboard.

Provides 6 interactive sections:
  1. Overview (project summary, pipeline diagram, honest PC-simulation status)
  2. Training Metrics (Conv-AE vs LSTM-AE validation MAE & loss curves)
  3. Anomaly Detection Demo (CSV upload / sample data, model switch, live threshold slider)
  4. Latency & Memory (PC-measured latency, model size, Tensor Arena, ESP32-S3 512KB SRAM bar)
  5. Federated Comparison (FedAvg vs FedProx vs FedNAG interactive charts & conclusion)
  6. Quantization Impact (FP32 vs INT8 size, latency, arena, and MAE comparison)

Includes a sidebar "Run Full Pipeline" button that executes training -> conversion ->
simulation -> federated -> demo sequentially with live progress updates.

Launch:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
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

DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
CONVERSION_DIR = PROJECT_ROOT / "conversion"
DEMO_DIR = PROJECT_ROOT / "demo"

TEAL = "#0f766e"
TEAL_LIGHT = "#14b8a6"
INDIGO = "#4338ca"
INDIGO_LIGHT = "#818cf8"
SLATE = "#64748b"
RED = "#dc2626"
AMBER = "#f59e0b"

st.set_page_config(
    page_title="MicroFed-AD | Edge Anomaly Detection Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Light industrial polish
st.markdown(
    """
    <style>
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #0f766e 100%);
        color: #f8fafc;
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1rem;
    }
    .hero-card h1 { color: #ffffff !important; margin: 0 0 0.3rem 0; font-size: 1.9rem; }
    .hero-card p { color: #e2e8f0; margin: 0; font-size: 0.98rem; }
    .status-pill {
        display: inline-block;
        background: rgba(245, 158, 11, 0.22);
        border: 1px solid #f59e0b;
        color: #fef3c7;
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-top: 0.65rem;
    }
    .pipeline-wrap {
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem;
        align-items: center;
        justify-content: space-between;
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin: 0.7rem 0 1.2rem 0;
    }
    .pipe-step {
        flex: 1 1 120px;
        background: #f1f5f9;
        border-top: 3px solid #0f766e;
        border-radius: 8px;
        padding: 0.65rem 0.75rem;
        text-align: center;
        font-size: 0.84rem;
    }
    .pipe-step b { display: block; color: #0f172a; margin-bottom: 0.15rem; }
    .pipe-step span { color: #475569; font-size: 0.76rem; }
    .pipe-arrow { color: #0f766e; font-weight: 700; font-size: 1.1rem; }
    .info-box {
        background: #eff6ff;
        border-left: 4px solid #2563eb;
        padding: 0.75rem 1rem;
        border-radius: 6px;
        font-size: 0.9rem;
        color: #1e3a8a;
        margin: 0.6rem 0;
    }
    .warn-box {
        background: #fffbeb;
        border-left: 4px solid #f59e0b;
        padding: 0.75rem 1rem;
        border-radius: 6px;
        font-size: 0.9rem;
        color: #78350f;
        margin: 0.6rem 0;
    }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_json_safe(path: Path) -> Optional[Dict]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_csv_safe(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def get_interpreter(model_path_str: str, mtime: float) -> Interpreter:
    """Cache the LiteRT interpreter by file path & mtime for instant slider updates."""
    interp = Interpreter(model_path=model_path_str)
    interp.allocate_tensors()
    return interp


def run_live_inference(
    df: pd.DataFrame, model_key: str
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray], List[str], str]:
    """Run quantized INT8 TFLite inference over uploaded or sample CSV data."""
    norm_params = load_norm_params()
    expected = norm_params.get("feature_cols", DEFAULT_FEATURE_COLS)
    feat_cols = infer_feature_columns(df, expected)
    if len(feat_cols) != norm_params["n_features"]:
        raise ValueError(
            f"The selected model expects {norm_params['n_features']} numeric sensor columns "
            f"({', '.join(expected)}), but this CSV has {len(feat_cols)} ({', '.join(feat_cols)})."
        )

    raw_feat = df[feat_cols].to_numpy(dtype=np.float32)
    if np.isnan(raw_feat).any():
        raw_feat = pd.DataFrame(raw_feat).interpolate(limit_direction="both").fillna(0.0).to_numpy(dtype=np.float32)

    scaled = apply_minmax(raw_feat, norm_params)
    timestamps = (
        df["timestamp"].astype(str).to_numpy()
        if "timestamp" in df.columns
        else np.array([f"step_{i}" for i in range(len(df))])
    )
    labels = df[LABEL_COL].to_numpy(dtype=np.int64) if LABEL_COL in df.columns else None

    X_win, y_win, ts_win = create_windows(
        scaled, labels=labels, timestamps=timestamps, window_size=WINDOW_SIZE, stride=1, label_mode="last"
    )

    is_conv = model_key == "conv-ae"
    tflite_path = CONVERSION_DIR / ("conv_ae_int8.tflite" if is_conv else "lstm_ae_int8.tflite")
    if not tflite_path.exists():
        raise FileNotFoundError(f"Missing {tflite_path.name}. Run conversion/convert.py first.")

    interp = get_interpreter(str(tflite_path), tflite_path.stat().st_mtime)
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    in_sc, in_zp = in_det["quantization"]
    out_sc, out_zp = out_det["quantization"]

    errors = []
    for i in range(len(X_win)):
        arr = X_win[i][None, None, :, :] if is_conv else X_win[i][None, :, :]
        q_in = np.clip(np.round(arr / in_sc + in_zp), -128, 127).astype(np.int8)
        interp.set_tensor(in_det["index"], q_in)
        interp.invoke()
        raw_out = interp.get_tensor(out_det["index"])
        recon = ((raw_out.astype(np.float32) - out_zp) * out_sc).reshape(WINDOW_SIZE, -1)
        errors.append(float(np.mean(np.abs(recon[-1] - X_win[i, -1]))))

    return np.asarray(errors), ts_win, y_win, feat_cols, tflite_path.name


def run_full_pipeline_ui() -> None:
    """Execute all 5 backend stages sequentially with live progress feedback."""
    steps = [
        ("Training Conv-AE & LSTM-AE baselines", [sys.executable, "-u", "models/train.py"]),
        ("Converting & INT8 quantizing to .tflite", [sys.executable, "-u", "conversion/convert.py"]),
        ("Running PC-side LiteRT inference simulation", [sys.executable, "-u", "simulation/run_inference.py"]),
        ("Running federated simulation (FedAvg/FedProx/FedNAG)", [sys.executable, "-u", "federated/simulate.py"]),
        ("Generating end-to-end demo & reports", [sys.executable, "-u", "demo/run_demo.py"]),
    ]
    prog = st.progress(0, text="Starting MicroFed-AD pipeline...")
    status = st.empty()
    log_box = st.expander("Pipeline Execution Logs", expanded=True)
    log_chunks: List[str] = []

    for idx, (label, cmd) in enumerate(steps, start=1):
        status.info(f"Step {idx}/{len(steps)}: {label} ...")
        res = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        log_chunks.append(f"=== {label} (exit={res.returncode}) ===\n{res.stdout}\n{res.stderr}")
        log_box.code("\n".join(log_chunks), language="text")
        if res.returncode != 0:
            prog.progress(idx / len(steps), text=f"Failed at: {label}")
            status.error(f"Pipeline stopped at step {idx} ({label}). See logs above.")
            return
        prog.progress(idx / len(steps), text=f"Completed: {label}")

    get_interpreter.clear()
    status.success("Full pipeline completed! All models, reports, and charts refreshed.")
    st.balloons()


# ---------------------------------------------------------------------------
# Sidebar Navigation & Controls
# ---------------------------------------------------------------------------
st.sidebar.markdown("## ⚡ MicroFed-AD")
st.sidebar.caption("Federated TinyML Anomaly Detection")

SECTIONS = [
    "Overview",
    "Training Metrics",
    "Anomaly Detection Demo",
    "Latency & Memory",
    "Federated Comparison",
    "Quantization Impact",
]
page = st.sidebar.radio(
    "Navigate",
    SECTIONS,
    help="Switch between project overview, training results, live interactive anomaly detection, ESP32-S3 memory/latency analysis, federated learning, and quantization impact.",
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Full Pipeline Control")
run_clicked = st.sidebar.button(
    "Run Full Pipeline",
    type="primary",
    width="stretch",
    help="Re-runs all 5 reproducible steps locally on your PC: baseline training, TFLite INT8 conversion, PC inference simulation, federated simulation, and demo report generation.",
)
st.sidebar.markdown("---")
st.sidebar.caption(
    "**Verification Status**\n\n"
    "PC simulation verified using Google LiteRT (`ai-edge-litert`) TFLite interpreter. "
    "ESP32-S3 hardware deployment is future work."
)

if run_clicked:
    run_full_pipeline_ui()


# Load shared artifacts
training_metrics = load_json_safe(REPORTS_DIR / "training_metrics.json")
latency_report = load_json_safe(REPORTS_DIR / "latency_memory_report.json")
quant_df = load_csv_safe(REPORTS_DIR / "quantization_comparison.csv")
fed_df = load_csv_safe(REPORTS_DIR / "federated_comparison.csv")
fed_rounds = load_json_safe(REPORTS_DIR / "federated_rounds.json")


# ---------------------------------------------------------------------------
# Section 1: Overview
# ---------------------------------------------------------------------------
if page == "Overview":
    st.markdown(
        """
        <div class="hero-card">
            <h1>MicroFed-AD: Federated Edge Anomaly Detection</h1>
            <p>End-to-end TinyML anomaly detection on industrial telemetry using normal-only autoencoders,
               genuine INT8 TFLite FlatBuffers, PC-side LiteRT inference simulation, and non-IID federated learning.</p>
            <span class="status-pill">PC simulation verified · ESP32-S3 hardware deployment is future work</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### End-to-End Pipeline Architecture")
    st.markdown(
        """
        <div class="pipeline-wrap">
            <div class="pipe-step"><b>1. Telemetry Data</b><span>UCI AI4I 2020 (24-step windows, 5 sensors)</span></div>
            <div class="pipe-arrow">→</div>
            <div class="pipe-step"><b>2. Baseline AE</b><span>Conv-AE &amp; LSTM-AE (normal data only)</span></div>
            <div class="pipe-arrow">→</div>
            <div class="pipe-step"><b>3. TFLite + INT8</b><span>FlatBuffer TFL3 &amp; PTQ quantization</span></div>
            <div class="pipe-arrow">→</div>
            <div class="pipe-step"><b>4. PC Simulation</b><span>LiteRT Interpreter latency &amp; SRAM check</span></div>
            <div class="pipe-arrow">→</div>
            <div class="pipe-step"><b>5. Federated Layer</b><span>FedAvg, FedProx, FedNAG (4 clients)</span></div>
            <div class="pipe-arrow">→</div>
            <div class="pipe-step"><b>6. Live Dashboard</b><span>Upload CSV, tune threshold, inspect alerts</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    if training_metrics and latency_report:
        conv_m = training_metrics["models"]["conv-ae"]
        conv_lm = latency_report["models"]["conv-ae"]
        c1.metric(
            "Conv-AE Val MAE",
            f"{conv_m['val_mae']:.4f}",
            delta=f"{conv_m['val_mae'] - training_metrics['reference_conv_ae_val_mae']:+.4f} vs ref",
            delta_color="inverse",
            help="Validation Mean Absolute Error on normal-only 24-step windows. Reference paper target is 0.0423.",
        )
        c2.metric(
            "INT8 Model Size",
            f"{conv_lm['model_size_kb']:.2f} KB",
            help="Actual file size of the full-integer quantized conv_ae_int8.tflite FlatBuffer binary.",
        )
        c3.metric(
            "Est. ESP32-S3 SRAM",
            f"{conv_lm['total_estimated_sram_kb']:.1f} KB",
            delta=f"{conv_lm['sram_margin_kb']:.1f} KB free of 512 KB",
            help="Model size + estimated Tensor Arena + 120 KB RTOS/runtime overhead compared against ESP32-S3's 512 KB SRAM.",
        )
        c4.metric(
            "PC Inference Latency",
            f"{conv_lm['pc_latency_ms']:.4f} ms",
            help="Mean single-window inference latency measured on PC using the LiteRT TFLite interpreter. Hardware latency on ESP32-S3 will differ.",
        )
    else:
        st.info("Reports not generated yet. Click **Run Full Pipeline** in the sidebar or run `python models/train.py` first.")

    st.markdown("### Model Comparison at a Glance")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            """
            **Conv-AE (Primary TinyML Edge Model)**
            - Compact 1D Convolutional Autoencoder (`CONV_2D` + `MAX_POOL_2D` + `RESIZE_NEAREST_NEIGHBOR`)
            - Ultra-small footprint ideal for 512 KB SRAM microcontrollers
            - Trained strictly on normal sensor windows (unsupervised anomaly detection)
            - INT8 quantization reduces both model binary size and Tensor Arena RAM
            """
        )
    with col_b:
        st.markdown(
            """
            **LSTM-AE (Recurrent Baseline)**
            - Sequence-to-sequence LSTM Encoder-Decoder with compressed latent bottleneck
            - Captures longer temporal dependencies across the 24-step window
            - Exported as unrolled standard TFLite ops (`FULLY_CONNECTED`, `LOGISTIC`, `TANH`, `MUL`, `ADD`)
            - Illustrates real TinyML trade-off between accuracy (AUC) and FlatBuffer metadata size
            """
        )

    st.markdown(
        """
        <div class="warn-box">
            <b>Honest Hardware Labeling:</b> All inference benchmarks in this dashboard were measured on PC using
            Google's <code>ai-edge-litert</code> TFLite Python interpreter (zero cloud APIs). No physical ESP32-S3 board
            is connected; microcontroller deployment and on-device latency measurement are planned future work.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if training_metrics:
        with st.expander("Dataset Summary (UCI AI4I 2020 Predictive Maintenance, ID 601)"):
            st.json(training_metrics["dataset_counts"])
            st.caption(f"Training backend: {training_metrics.get('backend', 'Unknown')}")


# ---------------------------------------------------------------------------
# Section 2: Training Metrics
# ---------------------------------------------------------------------------
elif page == "Training Metrics":
    st.title("Training Metrics & Convergence")
    st.caption("Conv-AE vs LSTM-AE trained strictly on normal industrial telemetry windows (window length = 24 steps).")

    if not training_metrics:
        st.info("Run `python models/train.py` first (or click **Run Full Pipeline** in the sidebar) to generate `reports/training_metrics.json`.")
    else:
        conv_m = training_metrics["models"]["conv-ae"]
        lstm_m = training_metrics["models"]["lstm-ae"]
        ref_mae = training_metrics["reference_conv_ae_val_mae"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Conv-AE Val MAE",
            f"{conv_m['val_mae']:.5f}",
            delta=f"{conv_m['val_mae'] - ref_mae:+.5f} vs ref {ref_mae:.4f}",
            delta_color="inverse",
            help="Lower MAE means tighter reconstruction of normal operating behavior.",
        )
        c2.metric(
            "LSTM-AE Val MAE",
            f"{lstm_m['val_mae']:.5f}",
            help="Validation Mean Absolute Error for LSTM-AE on held-out normal windows.",
        )
        c3.metric(
            "Conv-AE ROC-AUC (Last Step)",
            f"{conv_m['roc_auc_last_step_mae']:.4f}",
            help="Area Under the ROC Curve distinguishing true failures from normal operation using final-step reconstruction error.",
        )
        c4.metric(
            "LSTM-AE ROC-AUC (Last Step)",
            f"{lstm_m['roc_auc_last_step_mae']:.4f}",
            help="ROC-AUC achieved by LSTM-AE on the held-out test set.",
        )

        # Interactive Plotly curves
        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=("MSE Reconstruction Loss", "Validation MAE vs Reference Target"),
        )
        ec = list(range(1, len(conv_m["history"]["train_mse"]) + 1))
        el = list(range(1, len(lstm_m["history"]["train_mse"]) + 1))

        fig.add_trace(go.Scatter(x=ec, y=conv_m["history"]["train_mse"], name="Conv-AE Train MSE", line=dict(color=TEAL, width=2.2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=ec, y=conv_m["history"]["val_mse"], name="Conv-AE Val MSE", line=dict(color=TEAL_LIGHT, width=2, dash="dash")), row=1, col=1)
        fig.add_trace(go.Scatter(x=el, y=lstm_m["history"]["train_mse"], name="LSTM-AE Train MSE", line=dict(color=INDIGO, width=2.2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=el, y=lstm_m["history"]["val_mse"], name="LSTM-AE Val MSE", line=dict(color=INDIGO_LIGHT, width=2, dash="dash")), row=1, col=1)

        fig.add_trace(go.Scatter(x=ec, y=conv_m["history"]["val_mae"], name="Conv-AE Val MAE", line=dict(color=TEAL, width=2.4)), row=1, col=2)
        fig.add_trace(go.Scatter(x=el, y=lstm_m["history"]["val_mae"], name="LSTM-AE Val MAE", line=dict(color=INDIGO, width=2.4)), row=1, col=2)
        fig.add_hline(y=ref_mae, line_dash="dot", line_color=RED, annotation_text=f"Ref target {ref_mae:.4f}", row=1, col=2)

        fig.update_layout(height=420, hovermode="x unified", legend=dict(orientation="h", y=-0.2), margin=dict(t=45, b=60))
        fig.update_xaxes(title_text="Epoch", row=1, col=1)
        fig.update_xaxes(title_text="Epoch", row=1, col=2)
        fig.update_yaxes(title_text="MSE Loss", row=1, col=1)
        fig.update_yaxes(title_text="MAE (Normalized)", row=1, col=2)
        st.plotly_chart(fig, width="stretch")

        summary_tbl = pd.DataFrame(
            [
                {
                    "Model": "Conv-AE",
                    "Parameters": conv_m["parameters"],
                    "Epochs": conv_m["epochs"],
                    "Train Time (s)": conv_m["train_time_s"],
                    "Val MAE": conv_m["val_mae"],
                    "Test Normal MAE": conv_m["test_normal_mean_mae"],
                    "Test Anomaly MAE": conv_m["test_anomaly_mean_mae"],
                    "ROC-AUC (Last Step)": conv_m["roc_auc_last_step_mae"],
                    "F1 (Last Step)": conv_m["f1_last_step"],
                },
                {
                    "Model": "LSTM-AE",
                    "Parameters": lstm_m["parameters"],
                    "Epochs": lstm_m["epochs"],
                    "Train Time (s)": lstm_m["train_time_s"],
                    "Val MAE": lstm_m["val_mae"],
                    "Test Normal MAE": lstm_m["test_normal_mean_mae"],
                    "Test Anomaly MAE": lstm_m["test_anomaly_mean_mae"],
                    "ROC-AUC (Last Step)": lstm_m["roc_auc_last_step_mae"],
                    "F1 (Last Step)": lstm_m["f1_last_step"],
                },
            ]
        )
        st.markdown("### Baseline Comparison Table")
        st.dataframe(summary_tbl, width="stretch", hide_index=True)

        static_img = REPORTS_DIR / "loss_curves.png"
        if static_img.exists():
            with st.expander("View Saved Matplotlib Figure (`reports/loss_curves.png`)"):
                st.image(str(static_img), width="stretch")


# ---------------------------------------------------------------------------
# Section 3: Interactive Anomaly Detection Demo
# ---------------------------------------------------------------------------
elif page == "Anomaly Detection Demo":
    st.title("Interactive Anomaly Detection Demo")
    st.caption("Upload a CSV or choose sample equipment data, switch between quantized INT8 models, and drag the threshold slider to see live alerts.")

    if not (CONVERSION_DIR / "conv_ae_int8.tflite").exists() or not (PROJECT_ROOT / "models" / "normalization.json").exists():
        st.info("Models are not converted yet. Run `python models/train.py` and `python conversion/convert.py` (or click **Run Full Pipeline** in the sidebar).")
    else:
        ctrl1, ctrl2, ctrl3 = st.columns([1.2, 1.2, 1.6])

        with ctrl1:
            data_mode = st.radio(
                "Data Source",
                ["Sample Data", "Upload CSV"],
                horizontal=True,
                help="Choose built-in industrial equipment segments from UCI AI4I 2020 or upload your own CSV time-series file with 5 numeric sensor columns.",
            )

        with ctrl2:
            model_choice = st.selectbox(
                "Quantized Model (INT8 TFLite)",
                ["Conv-AE (INT8)", "LSTM-AE (INT8)"],
                help="Switch between the ultra-compact 1D Convolutional Autoencoder and the recurrent LSTM Autoencoder. Both execute locally via LiteRT.",
            )
            model_key = "conv-ae" if model_choice.startswith("Conv") else "lstm-ae"

        input_df: Optional[pd.DataFrame] = None
        source_label = ""
        with ctrl3:
            if data_mode == "Sample Data":
                sample_map = {
                    "Mixed Normal + Real Failures (200 steps)": DATA_DIR / "sample_mixed_anomaly.csv",
                    "High-Fault Segment (120 steps)": DATA_DIR / "sample_faulty.csv",
                    "Healthy Normal Segment (120 steps)": DATA_DIR / "sample_normal.csv",
                }
                picked = st.selectbox(
                    "Select Sample Segment",
                    list(sample_map.keys()),
                    help="Pick a pre-extracted real telemetry slice from UCI AI4I 2020 to test normal vs anomalous detection.",
                )
                p = sample_map[picked]
                if p.exists():
                    input_df = pd.read_csv(p)
                    source_label = picked
                else:
                    st.warning("Sample CSV missing. Run `python models/train.py` first.")
            else:
                uploaded = st.file_uploader(
                    "Upload Equipment Telemetry CSV",
                    type=["csv"],
                    help="Upload a CSV with at least 24 rows and 5 numeric sensor columns (e.g., Air temperature [K], Process temperature [K], Rotational speed [rpm], Torque [Nm], Tool wear [min]).",
                )
                if uploaded is not None:
                    input_df = pd.read_csv(uploaded)
                    source_label = f"Uploaded: {uploaded.name}"
                else:
                    st.info("Upload a CSV file above to run live INT8 anomaly detection.")

        if input_df is not None:
            try:
                errors, ts_win, y_win, feat_cols, tflite_name = run_live_inference(input_df, model_key)

                # Default threshold from latency_memory_report.json (95th percentile normal val)
                default_thr = 0.08
                if latency_report and model_key in latency_report.get("models", {}):
                    default_thr = float(latency_report["models"][model_key]["threshold_last_step_p95"])

                err_min = max(0.0, float(np.floor(errors.min() * 100) / 100))
                err_max = float(max(0.25, np.ceil(errors.max() * 100) / 100))
                default_thr_clamped = float(np.clip(default_thr, err_min, err_max))

                threshold = st.slider(
                    "Anomaly Threshold (Reconstruction Error MAE)",
                    min_value=float(err_min),
                    max_value=float(err_max),
                    value=default_thr_clamped,
                    step=0.002,
                    format="%.4f",
                    help="Windows with reconstruction error at or above this threshold are flagged as ANOMALY. Lower values increase sensitivity (more alerts); higher values reduce false alarms.",
                )

                judgments = np.where(errors >= threshold, "ANOMALY", "NORMAL")
                n_anom = int(np.sum(judgments == "ANOMALY"))
                n_norm = int(len(judgments) - n_anom)
                anom_pct = (n_anom / len(judgments)) * 100.0 if len(judgments) else 0.0

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Windows Scored", f"{len(errors)}", help="Total sliding 24-step windows evaluated by the INT8 TFLite model.")
                m2.metric("Detected Anomalies", f"{n_anom}", delta=f"{anom_pct:.1f}% of stream", delta_color="inverse", help="Count of windows whose reconstruction error meets or exceeds the slider threshold.")
                m3.metric("Normal Windows", f"{n_norm}", help="Windows operating below the anomaly threshold.")
                m4.metric("Peak Error", f"{errors.max():.4f}", help="Highest reconstruction error observed in the current segment.")

                if y_win is not None and len(np.unique(y_win)) > 0:
                    true_anom = int(np.sum(y_win == 1))
                    tp = int(np.sum((judgments == "ANOMALY") & (y_win == 1)))
                    st.caption(
                        f"Ground-truth labels detected in CSV: **{true_anom}** true failure windows · "
                        f"Caught by current threshold: **{tp}/{true_anom}**"
                    )

                # Interactive Plotly chart
                fig = go.Figure()
                x_idx = np.arange(len(errors))
                fig.add_trace(
                    go.Scatter(
                        x=x_idx,
                        y=errors,
                        mode="lines",
                        name="Reconstruction Error",
                        line=dict(color=TEAL, width=2.1),
                        customdata=ts_win,
                        hovertemplate="Window %{x}<br>Time: %{customdata}<br>Error: %{y:.5f}<extra></extra>",
                    )
                )
                fig.add_hline(
                    y=threshold,
                    line_dash="dash",
                    line_color=RED,
                    line_width=2,
                    annotation_text=f"Threshold: {threshold:.4f}",
                    annotation_position="top left",
                )
                anom_idx = np.where(judgments == "ANOMALY")[0]
                if len(anom_idx) > 0:
                    fig.add_trace(
                        go.Scatter(
                            x=anom_idx,
                            y=errors[anom_idx],
                            mode="markers",
                            name="Flagged Anomaly",
                            marker=dict(color=RED, size=8, symbol="circle"),
                            customdata=ts_win[anom_idx],
                            hovertemplate="ANOMALY at Window %{x}<br>Time: %{customdata}<br>Error: %{y:.5f}<extra></extra>",
                        )
                    )
                if y_win is not None:
                    gt_idx = np.where(y_win == 1)[0]
                    if len(gt_idx) > 0:
                        fig.add_trace(
                            go.Scatter(
                                x=gt_idx,
                                y=errors[gt_idx],
                                mode="markers",
                                name="True Failure (Label=1)",
                                marker=dict(color="rgba(0,0,0,0)", size=14, line=dict(color=AMBER, width=2.4)),
                            )
                        )
                fig.update_layout(
                    title=f"Live Reconstruction Error — {source_label} ({tflite_name})",
                    xaxis_title="Sliding Window Index (24-step window)",
                    yaxis_title="Reconstruction Error (Last-Step MAE)",
                    height=430,
                    hovermode="x unified",
                    legend=dict(orientation="h", y=-0.2),
                    margin=dict(t=50, b=60),
                )
                st.plotly_chart(fig, width="stretch")

                # Results Table
                res_df = pd.DataFrame(
                    {
                        "timestamp": ts_win,
                        "reconstruction_error": np.round(errors, 6),
                        "threshold": np.round(np.full(len(errors), threshold), 6),
                        "judgment": judgments,
                    }
                )
                if y_win is not None:
                    res_df["true_label"] = np.where(y_win == 1, "ANOMALY", "NORMAL")

                def style_judgment(val: str) -> str:
                    if val == "ANOMALY":
                        return "background-color: #fee2e2; color: #991b1b; font-weight: 600;"
                    return "background-color: #dcfce7; color: #166534;"

                st.markdown("### Judgment Table")
                show_only_anom = st.checkbox(
                    "Show only ANOMALY rows",
                    value=False,
                    help="Filter the table to inspect flagged anomalies quickly.",
                )
                display_df = res_df[res_df["judgment"] == "ANOMALY"] if show_only_anom else res_df
                st.dataframe(
                    display_df.style.map(style_judgment, subset=["judgment"]),
                    width="stretch",
                    hide_index=True,
                    height=300,
                )
                st.download_button(
                    "Download Judgment Results (CSV)",
                    data=res_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"microfed_ad_{model_key}_results.csv",
                    mime="text/csv",
                    help="Export the current timestamped anomaly judgments as a CSV file.",
                )
                st.caption(f"Sensors used: `{', '.join(feat_cols)}` · Inference runtime: local `ai-edge-litert` Interpreter (no cloud API).")

            except Exception as exc:
                st.error(f"Could not process input CSV: {exc}")


# ---------------------------------------------------------------------------
# Section 4: Latency & Memory
# ---------------------------------------------------------------------------
elif page == "Latency & Memory":
    st.title("Latency & Memory Report (ESP32-S3 Budget)")
    st.caption("Measured on PC using TFLite Micro / LiteRT interpreter; hardware latency will differ.")

    if not latency_report:
        st.info("Run `python simulation/run_inference.py` first (or click **Run Full Pipeline** in the sidebar) to generate `reports/latency_memory_report.json`.")
    else:
        model_sel = st.selectbox(
            "Inspect Quantized Model",
            ["Conv-AE (INT8)", "LSTM-AE (INT8)"],
            help="Select which quantized INT8 model's PC latency and estimated ESP32-S3 SRAM budget to inspect.",
        )
        mkey = "conv-ae" if model_sel.startswith("Conv") else "lstm-ae"
        m = latency_report["models"][mkey]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "PC Latency (Mean)",
            f"{m['pc_latency_ms']:.4f} ms",
            help="Average inference time per 24-step window measured on desktop CPU. Hardware latency on ESP32-S3 will differ.",
        )
        c2.metric(
            "Model Size (INT8)",
            f"{m['model_size_kb']:.2f} KB",
            help="FlatBuffer .tflite binary size stored on flash / mapped into memory.",
        )
        c3.metric(
            "Tensor Arena Est.",
            f"{m['tensor_arena_kb']:.2f} KB",
            help="Estimated working SRAM buffer for TFLite Micro intermediate activations and operator scratchpads.",
        )
        c4.metric(
            "PC Peak Python RAM",
            f"{m['pc_peak_python_memory_kb']:.1f} KB",
            help="Peak Python heap allocation tracked via tracemalloc during PC inference simulation.",
        )

        st.markdown("### ESP32-S3 512 KB SRAM Budget Check")
        sram_frac = min(1.0, float(m["total_estimated_sram_kb"]) / float(m["esp32_s3_sram_budget_kb"]))
        st.progress(
            sram_frac,
            text=f"{m['total_estimated_sram_kb']:.2f} KB / {m['esp32_s3_sram_budget_kb']:.0f} KB used ({m['sram_utilization_pct']:.1f}%) — {'FITS BUDGET ✅' if m['fits_esp32_s3'] else 'EXCEEDS BUDGET ❌'}",
        )
        st.code(
            f"{model_sel}:\n"
            f"  Model Binary        : {m['model_size_kb']:>7.2f} KB\n"
            f"  Tensor Arena (est.) : {m['tensor_arena_kb']:>7.2f} KB\n"
            f"  RTOS/Runtime Margin : {m['system_overhead_kb']:>7.2f} KB\n"
            f"  ---------------------------------\n"
            f"  Total SRAM Estimate : {m['total_estimated_sram_kb']:>7.2f} KB  <=  512.00 KB\n"
            f"  Available Headroom  : {m['sram_margin_kb']:>7.2f} KB",
            language="text",
        )

        # SRAM breakdown bar chart + reference hardware comparison
        col_l, col_r = st.columns(2)
        with col_l:
            fig_sram = go.Figure()
            for lbl, key_m in [("Conv-AE INT8", "conv-ae"), ("LSTM-AE INT8", "lstm-ae")]:
                mm = latency_report["models"][key_m]
                fig_sram.add_trace(go.Bar(name=lbl, x=["Model Size", "Tensor Arena", "RTOS Margin"], y=[mm["model_size_kb"], mm["tensor_arena_kb"], mm["system_overhead_kb"]]))
            fig_sram.update_layout(title="SRAM Component Breakdown (KB)", barmode="group", yaxis_title="KB", height=360)
            st.plotly_chart(fig_sram, width="stretch")

        with col_r:
            ref_ms = float(latency_report["reference_esp32_s3_conv_ae_ms"])
            conv_pc = float(latency_report["models"]["conv-ae"]["pc_latency_ms"])
            lstm_pc = float(latency_report["models"]["lstm-ae"]["pc_latency_ms"])
            fig_lat = go.Figure(
                go.Bar(
                    x=["Conv-AE INT8 (PC LiteRT)", "LSTM-AE INT8 (PC LiteRT)", "Ref Paper Conv-AE (ESP32-S3)"],
                    y=[conv_pc, lstm_pc, ref_ms],
                    marker_color=[TEAL, INDIGO, AMBER],
                    text=[f"{conv_pc:.4f} ms", f"{lstm_pc:.4f} ms", f"{ref_ms:.1f} ms"],
                    textposition="outside",
                )
            )
            fig_lat.update_layout(
                title="PC-Simulated vs Reference Hardware Latency (log scale)",
                yaxis_type="log",
                yaxis_title="Latency per 24-step window (ms, log)",
                height=360,
            )
            st.plotly_chart(fig_lat, width="stretch")

        st.markdown(
            f"""
            <div class="info-box">
                <b>Honest Comparison Note:</b> {latency_report['disclaimer']}.
                The reference paper reports <b>0.549 s (549 ms)</b> per 24-step window for Conv-AE on a physical ESP32-S3
                microcontroller (240 MHz Xtensa LX7), whereas desktop CPUs run at GHz clocks with SIMD/XNNPACK acceleration.
                Physical ESP32-S3 deployment is future work.
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Section 5: Federated Comparison
# ---------------------------------------------------------------------------
elif page == "Federated Comparison":
    st.title("Federated Learning Simulation (Non-IID)")
    st.caption("4 heterogeneous industrial clients partitioned by real machine tier (L/M/H) and ambient temperature regime.")

    if fed_df is None or fed_rounds is None:
        st.info("Run `python federated/simulate.py` first (or click **Run Full Pipeline** in the sidebar) to generate `reports/federated_comparison.csv`.")
    else:
        available = fed_df["strategy"].tolist()
        selected_strats = st.multiselect(
            "Select Aggregation Strategies to Compare",
            options=available,
            default=available,
            help="Toggle FedAvg, FedProx, and FedNAG to compare convergence curves and final anomaly detection performance under non-IID data.",
        )

        if not selected_strats:
            st.warning("Select at least one strategy to display comparison charts.")
        else:
            sub_df = fed_df[fed_df["strategy"].isin(selected_strats)]
            colors = {"FedAvg": SLATE, "FedProx": TEAL, "FedNAG": INDIGO}

            col1, col2 = st.columns(2)
            with col1:
                fig_conv = go.Figure()
                for strat in selected_strats:
                    hist = fed_rounds["histories"][strat]
                    fig_conv.add_trace(
                        go.Scatter(
                            x=[h["round"] for h in hist],
                            y=[h["val_mae"] for h in hist],
                            mode="lines+markers",
                            name=strat,
                            line=dict(color=colors.get(strat, TEAL), width=2.4),
                            marker=dict(size=5),
                        )
                    )
                fig_conv.update_layout(
                    title="Global Validation MAE vs Communication Round",
                    xaxis_title="Federated Round",
                    yaxis_title="Validation MAE (Lower is Better)",
                    height=390,
                    hovermode="x unified",
                )
                st.plotly_chart(fig_conv, width="stretch")

            with col2:
                fig_bar = go.Figure()
                fig_bar.add_trace(go.Bar(name="ROC-AUC (Last Step)", x=sub_df["strategy"], y=sub_df["final_roc_auc"], marker_color=TEAL, text=[f"{v:.3f}" for v in sub_df["final_roc_auc"]], textposition="outside"))
                fig_bar.add_trace(go.Bar(name="F1 Score (Last Step)", x=sub_df["strategy"], y=sub_df["final_f1"], marker_color=INDIGO, text=[f"{v:.3f}" for v in sub_df["final_f1"]], textposition="outside"))
                fig_bar.update_layout(
                    title="Final Anomaly Detection Performance (Non-IID)",
                    barmode="group",
                    yaxis=dict(title="Score (Higher is Better)", range=[0, 1.08]),
                    height=390,
                )
                st.plotly_chart(fig_bar, width="stretch")

            st.markdown("### Strategy Comparison Table")
            st.dataframe(sub_df, width="stretch", hide_index=True)

            with st.expander("Inspect Non-IID Client Partitions"):
                st.dataframe(pd.DataFrame(fed_rounds["clients"]), width="stretch", hide_index=True)

            st.markdown(
                f"""
                <div class="info-box">
                    <b>Key Takeaway:</b> {fed_rounds['conclusion']}
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Section 6: Quantization Impact
# ---------------------------------------------------------------------------
elif page == "Quantization Impact":
    st.title("Quantization Impact: FP32 vs INT8")
    st.caption("Post-training full-integer INT8 quantization verified inside Google's LiteRT (`ai-edge-litert`) TFLite interpreter.")

    if quant_df is None:
        st.info("Run `python conversion/convert.py` first (or click **Run Full Pipeline** in the sidebar) to generate `reports/quantization_comparison.csv`.")
    else:
        model_filter = st.multiselect(
            "Filter Models",
            options=quant_df["model"].unique().tolist(),
            default=quant_df["model"].unique().tolist(),
            help="Show or hide Conv-AE and LSTM-AE in the FP32 vs INT8 comparison charts.",
        )
        fdf = quant_df[quant_df["model"].isin(model_filter)]

        if fdf.empty:
            st.warning("Select at least one model to compare.")
        else:
            c1, c2 = st.columns(2)
            with c1:
                fig_sz = go.Figure()
                for prec, clr in [("FP32", SLATE), ("INT8", TEAL)]:
                    pdf = fdf[fdf["precision"] == prec]
                    fig_sz.add_trace(go.Bar(name=prec, x=pdf["model"], y=pdf["size_kb"], marker_color=clr, text=[f"{v:.2f} KB" for v in pdf["size_kb"]], textposition="outside"))
                fig_sz.update_layout(title="Model File Size (KB): FP32 vs INT8", barmode="group", yaxis_title="Size (KB)", height=360)
                st.plotly_chart(fig_sz, width="stretch")

            with c2:
                fig_lt = go.Figure()
                for prec, clr in [("FP32", SLATE), ("INT8", INDIGO)]:
                    pdf = fdf[fdf["precision"] == prec]
                    fig_lt.add_trace(go.Bar(name=prec, x=pdf["model"], y=pdf["latency_ms"], marker_color=clr, text=[f"{v:.4f} ms" for v in pdf["latency_ms"]], textposition="outside"))
                fig_lt.update_layout(title="PC Inference Latency (ms): FP32 vs INT8", barmode="group", yaxis_title="Latency (ms)", height=360)
                st.plotly_chart(fig_lt, width="stretch")

            fig_ar = go.Figure()
            for prec, clr in [("FP32", SLATE), ("INT8", AMBER)]:
                pdf = fdf[fdf["precision"] == prec]
                fig_ar.add_trace(go.Bar(name=prec, x=pdf["model"], y=pdf["tensor_arena_kb"], marker_color=clr, text=[f"{v:.2f} KB" for v in pdf["tensor_arena_kb"]], textposition="outside"))
            fig_ar.update_layout(title="Estimated Tensor Arena SRAM (KB): FP32 vs INT8", barmode="group", yaxis_title="Tensor Arena (KB)", height=320)
            st.plotly_chart(fig_ar, width="stretch")

            st.markdown("### Detailed Quantization Comparison Table")
            st.dataframe(fdf, width="stretch", hide_index=True)

            st.markdown(
                """
                <div class="info-box">
                    <b>Engineering Insight:</b> For <b>Conv-AE</b>, INT8 quantization shrinks the FlatBuffer binary by ~28%,
                    cuts estimated Tensor Arena memory by ~42%, and speeds up PC LiteRT inference with virtually zero MAE loss.
                    For unrolled <b>LSTM-AE</b>, Tensor Arena still drops, while the file size increases because each of the
                    hundreds of unrolled intermediate tensors carries a FlatBuffer <code>QuantizationParameters</code> metadata
                    table—a classic real-world reason why <b>Conv-AE</b> is preferred for microcontroller deployment.
                </div>
                """,
                unsafe_allow_html=True,
            )
