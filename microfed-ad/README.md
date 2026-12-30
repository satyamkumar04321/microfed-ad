# MicroFed-AD: Microcontroller-Based Federated Edge Intelligence for Industrial Equipment Anomaly Detection

A complete, reproducible TinyML anomaly detection framework targeting **ESP32-S3** using autoencoders trained **only on normal data** (vibration & temperature time series, 24-step window), **TFLite Micro INT8 quantization**, **PlatformIO/Arduino firmware**, and a **non-IID Federated Learning simulation layer** comparing **FedAvg**, **FedProx**, and **FedNAG**.

---

## Directory Structure

```text
microfed-ad/
├── data/
│   ├── generate_dataset.py      # Deterministic 5-regime industrial bearing CSV generator
│   ├── dataset.py               # CSV loader, MinMax scaler, windowing, NASA IMS converter
│   └── raw/                     # Generated train/val/test/demo CSV splits
├── models/
│   ├── architectures.py         # PyTorch Conv-AE and LSTM-AE definitions
│   ├── numpy_backend.py         # Exact mirror pure-NumPy engine (WDAC/fallback safe)
│   ├── train.py                 # Baseline training script (normal data only, seed=42)
│   └── checkpoints/             # Saved weights, scaler_params.json, training_metrics.json
├── conversion/
│   ├── tflite_builder.py        # Official TFLite v3 FlatBuffer compiler (zero Flex ops)
│   ├── convert.py               # FP32/INT8 conversion, ONNX export, LiteRT verification, C headers
│   └── artifacts/               # .tflite models, conv_ae.onnx, conversion_metrics.json
├── firmware/
│   ├── platformio.ini           # ESP32-S3 build configs (Internal SRAM & PSRAM targets)
│   ├── partitions.csv           # Custom partition table with 1.875 MB SPIFFS partition
│   ├── src/main.cpp             # SPIFFS loader + ring buffer + TFLite Micro inference + JSON UART
│   ├── include/                 # Generated conv_ae_model.h & lstm_ae_model.h
│   ├── data/                    # .tflite binaries ready for SPIFFS uploadfs
│   └── sim/host_pipeline_sim.py # Bit-exact PC-side simulation of ESP32-S3 firmware loop
├── federated/
│   ├── strategies.py            # PyTorch FedAvg / FedProx / FedNAG aggregators
│   ├── simulate.py              # K=5 non-IID FL simulation + plots + JSON metrics
│   └── results/                 # Saved federated weights & federated_metrics.json
├── reports/
│   ├── latency_memory_report.md # Size, Tensor Arena, parity & latency report
│   ├── federated_comparison.md  # FedAvg vs FedProx vs FedNAG comparison report
│   └── *.png                    # Training, convergence, fairness & ROC/F1 charts
├── demo/
│   ├── run_demo.py              # End-to-end streaming INT8 anomaly detection demo
│   ├── demo_anomaly_detection.png
│   └── demo_results.json
├── requirements.txt
└── README.md
```

---

## Environment Setup

```bash
pip install -r requirements.txt
```

> **Note on Windows Application Control (WDAC / Smart App Control)**
> On this host, `torch` (`_C.pyd`) and `tensorflow` (`_pywrap_tensorflow_common.dll`) native binaries were blocked with `WinError 4551`, while `ai-edge-litert 2.5.0`, `onnx 1.24.0`, `flatbuffers`, `numpy`, `scipy`, and `scikit-learn` all executed cleanly. Every script therefore defaults to `--backend auto`: it uses **PyTorch/TensorFlow** when importable, or transparently switches to the **exact mirror pure-NumPy engine + official LiteRT FlatBuffer v3 compiler**, with real `.tflite` verification executed in Google's **`ai-edge-litert`** runtime.

---

## Reproduction Steps

Run all commands from the `microfed-ad/` directory:

```bash
# 1. Generate deterministic multi-regime industrial CSV dataset (seed=42)
python data/generate_dataset.py

# 2. Train baseline Conv-AE and LSTM-AE (normal data only)
python models/train.py

# 3. Convert to TFLite Micro (FP32 & INT8), export ONNX, and emit ESP32-S3 C headers
python conversion/convert.py

# 4. Run PC-side bit-exact simulation of ESP32-S3 firmware loop
python firmware/sim/host_pipeline_sim.py --model conv_ae --save-json firmware/sim/sim_results_conv_ae.json
python firmware/sim/host_pipeline_sim.py --model lstm_ae --save-json firmware/sim/sim_results_lstm_ae.json

# 5. Simulate Federated Learning (K=5 non-IID: FedAvg vs FedProx vs FedNAG)
python federated/simulate.py

# 6. Run end-to-end streaming anomaly detection demo
python demo/run_demo.py
```

---

## Measured Summary Results

### Baseline & INT8 Quantized Models (Google LiteRT 2.5.0, PC Verified)

| Model | Params | `.tflite` Size | Arena Est. / Cfg | Val MAE | Test ROC-AUC | Test F1 | PC Latency | Memory Tier |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Conv-AE (INT8)** | 6,915 | **11.26 KB** | 9.0 / **24 KB** | **0.04131** *(ref ~0.0423)* | **0.9571** | **0.7827** | **0.0051 ms** | ESP32-S3 Internal SRAM |
| LSTM-AE (INT8-wt) | 61,411 | 242.80 KB | 414.0 / **416 KB** | 0.02912 | 0.9909 | 0.9401 | 0.1164 ms | ESP32-S3 External PSRAM |

*Paper ESP32-S3 hardware reference for Conv-AE: `0.549 s` (`549 ms`) per 24-step window.*

### Federated Learning (K=5 Non-IID, 30 Rounds, Conv-AE)

| Strategy | Val MAE ↓ | Worst Client MAE ↓ | ROC-AUC ↑ | PR-AUC ↑ | F1 ↑ |
|---|---:|---:|---:|---:|---:|
| Local-Only (Avg) | 0.12380 | — | 0.7615 | — | 0.0380 |
| FedAvg | 0.07780 | 0.10915 | 0.9054 | 0.8022 | 0.4330 |
| **FedProx** ($\mu=0.015$) | 0.08077 | **0.10495** | **0.9295** | **0.8590** | **0.5669** |
| **FedNAG** ($\beta=0.50$) | **0.07012** | **0.09458** | **0.9219** | **0.8413** | **0.5835** |

---

## Flashing to ESP32-S3 Hardware (PlatformIO)

```bash
cd firmware

# Recommended: Conv-AE in Internal SRAM (512 KB)
pio run -e esp32s3_conv_ae -t uploadfs   # Uploads /conv_ae_int8.tflite to SPIFFS
pio run -e esp32s3_conv_ae -t upload     # Flashes firmware
pio device monitor -b 115200             # Observe JSON latency & anomaly telemetry

# Comparison: LSTM-AE with External PSRAM enabled
pio run -e esp32s3_lstm_ae_psram -t uploadfs
pio run -e esp32s3_lstm_ae_psram -t upload
pio device monitor -b 115200
```

Expected serial output format:
```json
{"event":"ready","source":"spiffs","model_bytes":11528,"arena_used_bytes":...,"threshold":0.07331}
{"model":"conv_ae","window_id":1,"latency_ms":...,"mae":0.03496,"threshold":0.07331,"anomaly":0,"arena_used_kb":...,"free_internal_kb":...,"free_psram_kb":...}
```

---

## Using NASA IMS Bearing Dataset or Custom CSV

1. **Custom CSV**: Pass `--train-csv`, `--val-csv`, `--test-csv`, and `--feature-cols` directly to `models/train.py`.
2. **NASA IMS ASCII snapshots**: Use `convert_nasa_ims_folder(ims_dir, output_csv)` in `data/dataset.py` to convert raw tab-separated 20,480-row bearing snapshots into compact RMS vibration/energy CSVs compatible with the entire pipeline.

## Detailed Reports
- [Latency, Memory & Quantization Report](reports/latency_memory_report.md)
- [Federated Learning Comparison Report](reports/federated_comparison.md)
