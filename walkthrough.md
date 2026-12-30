# MicroFed-AD — Walkthrough & Verification Report

> **Final Verification Statement:** Inference verified on PC using TFLite Micro interpreter (`ai-edge-litert`); ESP32-S3 hardware deployment is future work. Model size and Tensor Arena usage are within ESP32-S3's 512KB SRAM budget.

---

## 1. Environment & Dataset

- **Dataset:** Real **UCI AI4I 2020 Predictive Maintenance Dataset** (ID `601`, downloaded to [ai4i2020.csv](file:///d:/ai%20and%20ml%20project%202026%20dec/data/ai4i2020.csv), 10,000 rows, 339 machine failures).
- **Sensor Features (5 channels, window = 24 steps):** `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`.
- **Leak-free split (`SEED = 42`):**
  - Training (strictly normal windows): **3,759**
  - Validation (strictly normal windows): **841**
  - Test (held-out normal + all failures): **865 normal + 339 failure = 1,204**
- **Runtime Note:** On this Windows host, Windows Application Control (`WinError 4551`) blocked unsigned `torch._C.pyd` and `_pywrap_tensorflow_internal.pyd` DLLs. Rather than modifying any OS policy, the project ran cleanly with exact vectorized NumPy backpropagation + Adam ([numpy_ae.py](file:///d:/ai%20and%20ml%20project%202026%20dec/models/numpy_ae.py)), genuine `TFL3` FlatBuffer serialization ([convert.py](file:///d:/ai%20and%20ml%20project%202026%20dec/conversion/convert.py)), and Google's official `ai-edge-litert` Python interpreter. Standard PyTorch `nn.Module` counterparts are included in [architectures.py](file:///d:/ai%20and%20ml%20project%202026%20dec/models/architectures.py).

---

## 2. Task 1 — Baseline Model Training

Command: `python models/train.py`

| Model | Parameters | Epochs | Val MAE (Normal) | Reference Target | Test ROC-AUC (Last Step) | Test F1 (Last Step) |
|---|---:|---:|---:|---:|---:|---:|
| **Conv-AE** | 1,293 | 55 | **0.04885** | 0.0423 | 0.6833 | 0.3215 |
| **LSTM-AE** | 3,391 | 45 | 0.06139 | — | **0.8062** | **0.3901** |

Artifacts generated:
- [conv_ae.npz](file:///d:/ai%20and%20ml%20project%202026%20dec/models/conv_ae.npz), [lstm_ae.npz](file:///d:/ai%20and%20ml%20project%202026%20dec/models/lstm_ae.npz), [normalization.json](file:///d:/ai%20and%20ml%20project%202026%20dec/models/normalization.json)
- [training_metrics.json](file:///d:/ai%20and%20ml%20project%202026%20dec/reports/training_metrics.json)
- [loss_curves.png](file:///d:/ai%20and%20ml%20project%202026%20dec/reports/loss_curves.png)
- Sample CSVs: [sample_normal.csv](file:///d:/ai%20and%20ml%20project%202026%20dec/data/sample_normal.csv), [sample_mixed_anomaly.csv](file:///d:/ai%20and%20ml%20project%202026%20dec/data/sample_mixed_anomaly.csv), [sample_faulty.csv](file:///d:/ai%20and%20ml%20project%202026%20dec/data/sample_faulty.csv)

---

## 3. Task 2 — TFLite Conversion & INT8 Quantization

Command: `python conversion/convert.py`  
All 4 exported `.tflite` FlatBuffers passed validation and executed inside Google's `ai_edge_litert.interpreter.Interpreter`.

| Model | Precision | Size (KB) | Tensor Arena (KB) | Total Est. SRAM (KB) | Fits 512 KB? | PC Latency (ms) | Val MAE |
|---|---|---:|---:|---:|:---:|---:|---:|
| **Conv-AE** | FP32 | 6.96 | 16.75 | 143.71 | Yes | 0.0071 | 0.05070 |
| **Conv-AE** | **INT8** | **4.99** (-28.3%) | **9.69** (-42.1%) | **134.68** | **Yes** | **0.0062** | **0.05087** |
| **LSTM-AE** | FP32 | 94.22 | 10.31 | 224.53 | Yes | 0.0294 | 0.06094 |
| **LSTM-AE** | INT8 | 119.67 | 8.58 | 248.25 | Yes | 0.0463 | 0.06569 |

*Key insight:* For `Conv-AE`, full INT8 quantization shrinks both binary size (-28.3%) and Tensor Arena (-42.1%) with only +0.00017 MAE drift. For unrolled `LSTM-AE`, Tensor Arena drops (-16.8%), while file size rises because hundreds of unrolled intermediate tensors carry FlatBuffer `QuantizationParameters` metadata tables—highlighting why `Conv-AE` is preferred for microcontroller flash/SRAM efficiency.

Artifact: [quantization_comparison.csv](file:///d:/ai%20and%20ml%20project%202026%20dec/reports/quantization_comparison.csv)

---

## 4. Task 3 — PC-Side TFLite Micro / LiteRT Inference Simulation

Command: `python simulation/run_inference.py`  
> Measured on PC using TFLite Micro interpreter (`ai-edge-litert`); hardware latency will differ.

| Metric | Conv-AE (INT8) | LSTM-AE (INT8) |
|---|---:|---:|
| PC Mean Latency (ms / 24-step window) | `0.0096` | `0.0418` |
| PC P95 Latency (ms) | `0.0158` | `0.0762` |
| PC Peak Python Memory (KB) | `180.50` | `172.82` |
| Model File Size (KB) | `4.99` | `119.67` |
| Estimated Tensor Arena (KB) | `9.69` | `8.58` |
| RTOS / Runtime Margin (KB) | `120.00` | `120.00` |
| **Total Estimated SRAM (KB)** | **`134.68 / 512.00`** | **`248.25 / 512.00`** |
| SRAM Headroom (KB) | `377.32` | `263.75` |
| Test ROC-AUC (Last-Step MAE) | `0.7804` | `0.8251` |
| Reference Paper ESP32-S3 Latency (Conv-AE) | `549.0 ms` (0.549 s) | — |

Artifact: [latency_memory_report.json](file:///d:/ai%20and%20ml%20project%202026%20dec/reports/latency_memory_report.json) & [latency_memory_report.md](file:///d:/ai%20and%20ml%20project%202026%20dec/reports/latency_memory_report.md)

---

## 5. Task 4 — Federated Learning Simulation (Non-IID)

Command: `python federated/simulate.py`  
4 heterogeneous industrial client fleets (18 communication rounds, 2 local epochs, local normal data only):
- Client 1 (`L`-Tier, Cooler): 1,102 windows (mean norm air temp `0.253`)
- Client 2 (`L`-Tier, Warmer): 1,109 windows (mean norm air temp `0.607`)
- Client 3 (`M`-Tier, Mixed): 1,161 windows (mean norm air temp `0.441`)
- Client 4 (`H`-Tier, Precision): 387 windows (mean norm air temp `0.405`)

| Strategy | Final Val MAE | Best Val MAE | Final ROC-AUC | Final F1 |
|---|---:|---:|---:|---:|
| **FedAvg** | 0.05341 | 0.05331 | 0.7582 | 0.4119 |
| **FedProx** (`mu=0.05`) | 0.06576 | 0.06576 | **0.8202** (+0.0620) | **0.5128** (+0.1009) |
| **FedNAG** (`beta=0.6`) | **0.04860** | **0.04860** | 0.7771 (+0.0189) | 0.4305 (+0.0186) |

*Conclusion:* Both **FedProx** and **FedNAG** outperform **FedAvg** under non-IID distribution—`FedNAG` achieves the lowest global validation MAE (`0.04860`), while `FedProx` achieves the strongest anomaly separation (`ROC-AUC 0.8202`, `F1 0.5128`).

Artifacts: [federated_comparison.csv](file:///d:/ai%20and%20ml%20project%202026%20dec/reports/federated_comparison.csv), [federated_comparison.png](file:///d:/ai%20and%20ml%20project%202026%20dec/reports/federated_comparison.png), [federated_comparison.md](file:///d:/ai%20and%20ml%20project%202026%20dec/reports/federated_comparison.md)

---

## 6. Task 5 — End-to-End Demonstration

Command: `python demo/run_demo.py`  
Ran quantized `conv_ae_int8.tflite` on [sample_mixed_anomaly.csv](file:///d:/ai%20and%20ml%20project%202026%20dec/data/sample_mixed_anomaly.csv):
- **177** sliding 24-step windows scored
- **3** high-confidence anomalies flagged at p95 threshold `0.1534` (directly catching peak true failure spikes at windows 27 and 171 plus an alert adjacent to clustered failures at window 139)

Artifacts: [demo_results.csv](file:///d:/ai%20and%20ml%20project%202026%20dec/demo/demo_results.csv) & [demo_reconstruction.png](file:///d:/ai%20and%20ml%20project%202026%20dec/demo/demo_reconstruction.png)

---

## 7. Task 6 — Interactive Streamlit Dashboard Verification

Live URL: **`http://localhost:8501`** (server running as background daemon)

- **Headless browser note:** Chrome remote debugging (`DevToolsActivePort`) was unavailable on this machine, so visual screenshot clicking could not attach to Chrome.
- **Automated Streamlit `AppTest` verification (100% PASS, zero exceptions, zero deprecation warnings):**
  - `Overview`: 4 KPI metrics, honest status banner, pipeline diagram, sidebar `Run Full Pipeline` button verified.
  - `Training Metrics`: 4 metrics, Plotly loss curves, comparison table verified.
  - `Anomaly Detection Demo`:
    - Default `Conv-AE (INT8)` → **3** detected anomalies.
    - Switched model to `LSTM-AE (INT8)` → **22** detected anomalies.
    - Adjusted threshold slider to `0.0400` → **157** detected anomalies (live update confirmed).
    - Toggled Data Source to `Upload CSV` → file uploader widget rendered cleanly.
    - Enabled `Show only ANOMALY rows` checkbox → table filtered cleanly.
  - `Latency & Memory`: 4 metrics, ESP32-S3 512 KB SRAM progress bar, calculation block, reference paper comparison (`549 ms`) verified.
  - `Federated Comparison`: interactive multiselect filtered `['FedProx', 'FedNAG']` cleanly alongside 2 tables and charts.
  - `Quantization Impact`: model filter `['Conv-AE']` updated FP32 vs INT8 charts and table cleanly.
