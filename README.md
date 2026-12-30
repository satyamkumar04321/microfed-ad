# MicroFed-AD: Federated Edge Intelligence Framework for Industrial Equipment Anomaly Detection

**PC-Simulated TinyML Deployment with Interactive Streamlit Dashboard**

> **Verification Status:** Inference verified on PC using TFLite Micro / LiteRT interpreter (`ai-edge-litert`); ESP32-S3 hardware deployment is future work. Model size and Tensor Arena usage are within ESP32-S3's 512KB SRAM budget.

---

## Overview

MicroFed-AD is a complete, reproducible, 100% local edge anomaly detection pipeline for industrial equipment telemetry (UCI **AI4I 2020 Predictive Maintenance Dataset**, ID 601 — 10,000 samples across air temperature, process temperature, rotational speed, torque, and tool wear):

1. **Normal-Only Autoencoder Baselines** (`Conv-AE` and `LSTM-AE`) trained strictly on normal 24-step windows.
2. **Genuine TFLite (`TFL3`) FlatBuffer Export & INT8 Post-Training Quantization** using Google's official `ai-edge-litert` schema + `flatbuffers`.
3. **PC-Side TFLite Micro / LiteRT Inference Simulation** measuring actual latency, peak memory, and ESP32-S3 512 KB SRAM budget compliance.
4. **Non-IID Federated Learning Simulation** comparing `FedAvg`, `FedProx`, and `FedNAG` across 4 heterogeneous industrial client fleets (partitioned by machine tier `L/M/H` and ambient temperature).
5. **End-to-End Demo & Automated Reports** (CSV + PNG + Markdown).
6. **Human-Interactive Streamlit Dashboard** with CSV upload, live threshold slider, model switch, SRAM progress bar, and one-click **"Run Full Pipeline"** execution.

---

## Directory Structure

```text
microfed-ad/                 # Workspace root
├── data/                    # Raw dataset (ai4i2020.csv), downloader, pipeline, sample CSVs
│   ├── download_data.py
│   ├── data_pipeline.py
│   ├── sample_normal.csv
│   ├── sample_mixed_anomaly.csv
│   └── sample_faulty.csv
├── models/                  # Model definitions & training script
│   ├── architectures.py     # PyTorch nn.Module definitions (ConvAE, LSTMAE)
│   ├── numpy_ae.py          # Pure-NumPy analytical backprop + Adam engine
│   ├── train.py             # Baseline training & metrics script
│   ├── conv_ae.npz
│   ├── lstm_ae.npz
│   └── normalization.json
├── conversion/              # TFLite FlatBuffer export & INT8 PTQ quantization
│   ├── convert.py
│   ├── conv_ae_fp32.tflite
│   ├── conv_ae_int8.tflite
│   ├── lstm_ae_fp32.tflite
│   └── lstm_ae_int8.tflite
├── simulation/              # PC-side LiteRT / TFLite Micro inference simulation
│   └── run_inference.py
├── federated/               # Non-IID Federated Learning simulation
│   └── simulate.py
├── reports/                 # Measured JSON/CSV/PNG/MD evaluation reports
│   ├── training_metrics.json
│   ├── loss_curves.png
│   ├── quantization_comparison.csv
│   ├── latency_memory_report.json
│   ├── latency_memory_report.md
│   ├── federated_comparison.csv
│   ├── federated_comparison.png
│   └── federated_comparison.md
├── demo/                    # End-to-end demonstration script & output
│   ├── run_demo.py
│   ├── demo_results.csv
│   └── demo_reconstruction.png
├── dashboard/               # Interactive Streamlit dashboard
│   └── app.py
├── .streamlit/config.toml
├── requirements.txt
└── README.md
```

---

## Environment & Backend Note

Install dependencies:

```bash
pip install -r requirements.txt
```

> **Windows Application Control Note:** On hosts where Windows Application Control blocks unsigned `torch._C.pyd` / `_pywrap_tensorflow_internal.pyd` DLLs (`WinError 4551`), MicroFed-AD automatically uses:
> - `models/numpy_ae.py` — exact vectorized analytical backpropagation + Adam training for the same `Conv-AE` and `LSTM-AE` architectures (PyTorch `nn.Module` counterparts remain in `models/architectures.py`).
> - `conversion/convert.py` — direct `TFL3` FlatBuffer serialization using Google's `ai_edge_litert.schema_py_generated` + `flatbuffers`.
> - `ai_edge_litert.interpreter.Interpreter` — Google's official TFLite / LiteRT runtime for real INT8 execution on PC.

---

## Quick Reproduction Steps

All scripts use fixed random seed `SEED = 42` for full reproducibility:

```bash
# 0. Download dataset (already included at data/ai4i2020.csv)
python data/download_data.py

# 1. Data pipeline + baseline Conv-AE & LSTM-AE training
python models/train.py

# 2. TFLite FlatBuffer export + INT8 quantization + ESP32-S3 SRAM verification
python conversion/convert.py

# 3. PC-side TFLite Micro / LiteRT inference simulation
python simulation/run_inference.py

# 4. Federated learning simulation (FedAvg vs FedProx vs FedNAG, 4 non-IID clients)
python federated/simulate.py

# 5. End-to-end demo script + Markdown reports
python demo/run_demo.py

# 6. Launch the interactive Streamlit dashboard
streamlit run dashboard/app.py
```

You can also re-run steps 1–5 in one click using the **"Run Full Pipeline"** button in the dashboard sidebar.

---

## Expected / Measured Key Outputs

| Metric | Conv-AE (INT8) | LSTM-AE (INT8) | Notes |
|---|---:|---:|---|
| Baseline Val MAE (FP32 / NumPy) | `0.04885` | `0.06139` | Ref target for Conv-AE: `0.0423` |
| TFLite INT8 Val MAE | `0.05087` | `0.06569` | Minimal quantization drift on Conv-AE |
| Model File Size | `4.99 KB` | `119.67 KB` | Unrolled LSTM carries metadata overhead |
| Estimated Tensor Arena | `9.69 KB` | `8.58 KB` | Well inside ESP32-S3 SRAM |
| Total Est. SRAM (+120 KB RTOS) | `134.68 / 512 KB` | `248.25 / 512 KB` | **Both fit ESP32-S3 512 KB budget** |
| PC Mean Latency / 24-step window | `~0.006–0.010 ms` | `~0.042 ms` | Desktop CPU; ref ESP32-S3 paper: `549 ms` |
| Test ROC-AUC (Last-Step MAE) | `0.7804` | `0.8251` | Unsupervised (trained on normal only) |

### Federated Learning (4 Non-IID Clients, 18 Rounds)

| Strategy | Final Val MAE | Final ROC-AUC | Final F1 |
|---|---:|---:|---:|
| **FedAvg** | `0.05341` | `0.7582` | `0.4119` |
| **FedProx** (`mu=0.05`) | `0.06576` | **`0.8202`** | **`0.5128`** |
| **FedNAG** (`beta=0.6`) | **`0.04860`** | `0.7771` | `0.4305` |

---

## Dashboard Screenshots

Real captures from `http://localhost:8501` saved under `docs/screenshots/`:

- **Overview:** ![Overview](docs/screenshots/01_overview.png)
- **Training Metrics:** ![Training Metrics](docs/screenshots/02_training_metrics.png)
- **Interactive Anomaly Detection Demo:** ![Anomaly Detection Demo](docs/screenshots/03_anomaly_demo.png)
- **Latency & Memory (ESP32-S3 512 KB SRAM):** ![Latency & Memory](docs/screenshots/04_latency_memory.png)
- **Federated Comparison:** ![Federated Comparison](docs/screenshots/05_federated_comparison.png)
- **Quantization Impact:** ![Quantization Impact](docs/screenshots/06_quantization_impact.png)

---

## Deploy on Render (1-Click Blueprint)

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/satyamkumar04321/microfed-ad)

Manual Render Web Service settings (if not using `render.yaml`):
- **Environment:** `Python 3` (`PYTHON_VERSION=3.12.7`)
- **Build Command:** `pip install --upgrade pip && pip install -r requirements.txt`
- **Start Command:** `streamlit run dashboard/app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true --server.enableCORS false --server.enableXsrfProtection false`
- **Health Check Path:** `/_stcore/health`

---

## Disclaimer

Measured on PC using Google's `ai-edge-litert` TFLite Python interpreter; hardware latency will differ on a 240 MHz ESP32-S3 microcontroller. Physical ESP32-S3 deployment is listed as future work.
