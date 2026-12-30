# MicroFed-AD — Implementation Plan

**Project:** Federated Edge Intelligence Framework for Industrial Equipment Anomaly Detection (PC-Simulated TinyML Deployment with Interactive Dashboard)  
**Target Environment:** Local Windows PC (no physical ESP32-S3 required; zero cloud APIs)  
**Seed:** `42` (fixed across all data splits, model initialization, quantization calibration, and federated simulation)

---

## Architecture Overview

```mermaid
flowchart LR
    A["UCI AI4I 2020 CSV\n(10,000 rows, 5 sensors)"] --> B["Windowing & Split\n(24-step, normal-only train)"]
    B --> C["Baseline Autoencoders\nConv-AE & LSTM-AE"]
    C --> D["TFL3 FlatBuffer Export\nFP32 & Full-INT8 PTQ"]
    D --> E["PC LiteRT Simulation\nLatency, Peak RAM & SRAM Check"]
    B --> F["Federated Simulation\nFedAvg / FedProx / FedNAG\n(4 Non-IID Clients)"]
    D --> G["Demo & Reports\ndemo_results.csv + MD/PNG"]
    E --> H["Interactive Streamlit Dashboard\n(6 Sections + Run Full Pipeline)"]
    F --> H
    G --> H
```

---

## Environment Adaptation Decision

During environment verification on Windows 11 / Python 3.14.6:
- **Blocked by Windows Application Control (`WinError 4551`):** `torch._C.pyd` and `tensorflow._pywrap_tensorflow_internal.pyd`.
- **Available and verified:** `numpy 2.5.2`, `scipy 1.18.1`, `pandas 3.0.5`, `scikit-learn 1.9.0`, `matplotlib 3.11.1`, `plotly 7.1.0`, `streamlit 1.62.0`, `flatbuffers 25.12.19`, and Google's **`ai-edge-litert 2.5.0`** (`Interpreter` + `schema_py_generated`).

Rather than bypassing any OS policy, the project implements:
1. **Standard PyTorch `nn.Module` definitions** in [architectures.py](file:///d:/ai%20and%20ml%20project%202026%20dec/models/architectures.py) for portable Linux/macOS/Windows environments.
2. **Exact vectorized NumPy analytical backpropagation + Adam** in [numpy_ae.py](file:///d:/ai%20and%20ml%20project%202026%20dec/models/numpy_ae.py) matching the identical `Conv-AE` and `LSTM-AE` architectures.
3. **Genuine `TFL3` FlatBuffer serialization & INT8 PTQ** in [convert.py](file:///d:/ai%20and%20ml%20project%202026%20dec/conversion/convert.py) using Google's official `ai_edge_litert.schema_py_generated` + `flatbuffers`.
4. **Authentic PC-side TFLite execution** using `ai_edge_litert.interpreter.Interpreter` in both conversion verification, [run_inference.py](file:///d:/ai%20and%20ml%20project%202026%20dec/simulation/run_inference.py), [run_demo.py](file:///d:/ai%20and%20ml%20project%202026%20dec/demo/run_demo.py), and the live Streamlit dashboard.

---

## Task Breakdown

1. **Task 1 — Data Pipeline & Baseline Models (`data/`, `models/`)**
   - Download real UCI AI4I 2020 Predictive Maintenance dataset (`data/ai4i2020.csv`).
   - Implement 24-step sliding windowing, strict zero-leakage block splits (70% normal train / 15% normal val / 15% normal + all failures test), and normal-only Min-Max scaler persisted to `models/normalization.json`.
   - Train `Conv-AE` (55 epochs, cosine LR) and `LSTM-AE` (45 epochs, cosine LR) strictly on normal windows.
   - Export `reports/training_metrics.json`, `reports/loss_curves.png`, and sample CSVs (`sample_normal.csv`, `sample_mixed_anomaly.csv`, `sample_faulty.csv`).

2. **Task 2 — TFLite Conversion & INT8 Quantization (`conversion/convert.py`)**
   - Build genuine FP32 and full-integer INT8 `.tflite` FlatBuffers for both `Conv-AE` (per-channel symmetric conv weights, asymmetric activations, INT32 biases) and `LSTM-AE` (unrolled standard TFLite ops with shared weights).
   - Verify all 4 `.tflite` binaries inside `ai_edge_litert.interpreter.Interpreter`.
   - Estimate Tensor Arena SRAM and check total SRAM against ESP32-S3's 512 KB budget (including 120 KB RTOS/runtime overhead).
   - Export `reports/quantization_comparison.csv` and `reports/quantization_summary.json`.

3. **Task 3 — PC-Side TFLite Micro Inference Simulation (`simulation/run_inference.py`)**
   - Run full streaming pipeline on held-out test windows via `ai_edge_litert.interpreter.Interpreter`.
   - Measure per-window latency (mean, median, p95, min, max) and peak Python memory via `tracemalloc`.
   - Save `reports/latency_memory_report.json` with reference ESP32-S3 latency (`549 ms`) and honest PC-measured disclaimers.

4. **Task 4 — Federated Learning Simulation (`federated/simulate.py`)**
   - Partition normal training data into 4 non-IID industrial client fleets using real machine quality tiers (`L`, `M`, `H`) and ambient air temperature quantiles.
   - Implement and compare `FedAvg`, `FedProx` ($\mu = 0.05$), and `FedNAG` ($\beta = 0.6$) across 18 communication rounds.
   - Save `reports/federated_comparison.csv`, `reports/federated_rounds.json`, and `reports/federated_comparison.png`.

5. **Task 5 — Demonstration Script & Markdown Reports (`demo/run_demo.py`)**
   - Run quantized INT8 TFLite inference on `data/sample_mixed_anomaly.csv`.
   - Generate `demo/demo_results.csv`, `demo/demo_reconstruction.png`, `reports/latency_memory_report.md`, and `reports/federated_comparison.md`.

6. **Task 6 — Interactive Streamlit Dashboard (`dashboard/app.py`)**
   - 6 sidebar-navigated sections: Overview, Training Metrics, Anomaly Detection Demo, Latency & Memory, Federated Comparison, Quantization Impact.
   - Interactive widgets with tooltips: CSV upload / sample selector, model switch, live threshold slider, ANOMALY filter, strategy multiselect, model filter, and **"Run Full Pipeline"** button.
   - Graceful fallback info messages if any JSON/CSV report is missing.

7. **Task 7 — Documentation & Verification**
   - Write `README.md` with reproduction commands and screenshot placeholders, `requirements.txt`, `implementation_plan.md`, and `walkthrough.md`.
   - Launch Streamlit locally and verify all 6 sections and interactive controls in Chrome via the browser subagent.
