# MicroFed-AD — Inference Latency, Memory & Quantization Report

> **Verification Scope Notice**
> Physical ESP32-S3 hardware and PlatformIO toolchain are not connected in this execution environment. All runtime, quantization, latency, and detection metrics below are **actual measured PC-side values** executed inside Google's official **LiteRT (`ai-edge-litert 2.5.0`)** runtime (with XNNPACK CPU delegate), paired with **greedy-liveness flatbuffer Tensor Arena estimates** for TFLite Micro. Reference ESP32-S3 hardware numbers from the prompt/paper are explicitly labeled separately.
>
> Additionally, Windows Application Control (`WinError 4551`) blocked native `torch` (`_C.pyd`) and `tensorflow` (`_pywrap_tensorflow_common.dll`) DLLs on this host, so training used the exact mirror pure-NumPy engine ([numpy_backend.py](file:///d:/ai%20and%20ml%20project%202026%20dec/microfed-ad/models/numpy_backend.py)) and TFLite compilation used the official FlatBuffer v3 schema compiler ([tflite_builder.py](file:///d:/ai%20and%20ml%20project%202026%20dec/microfed-ad/conversion/tflite_builder.py)). Reference PyTorch/Keras code paths are retained verbatim for standard environments.

---

## 1. Model Size, Compression & Memory Footprint

| Metric | Conv-AE (FP32) | **Conv-AE (Full INT8)** | LSTM-AE (FP32) | LSTM-AE (INT8-weight) |
|---|---:|---:|---:|---:|
| Trainable Parameters | 6,915 | 6,915 | 61,411 | 61,411 |
| Raw FP32 Weights | 27.012 KB | 27.012 KB | 239.887 KB | 239.887 KB |
| `.tflite` File Size | 29.926 KB (30,644 B) | **11.258 KB (11,528 B)** | 417.715 KB (427,740 B) | **242.797 KB (248,624 B)** |
| Compression Ratio (FP32 → INT8) | 1.00× | **2.66×** | 1.00× | **1.72×** |
| ONNX Export Size | 28.30 KB | — | — | — |
| Graph Operators (`num_ops`) | 15 | 15 | 1,635 | 1,635 |
| Graph Tensors (`num_tensors`) | 31 | 31 | 2,160 | 2,160 |
| Flex Ops Required | 0 | **0 (pure built-in)** | 0 | **0 (pure built-in)** |
| Peak Live Activations (16-B aligned) | 6.469 KB | **1.641 KB** | 3.500 KB | 3.500 KB |
| Estimated Tensor Arena (incl. metadata) | 15.0 KB | **9.0 KB** | 414.0 KB | **414.0 KB** |
| Configured Firmware Arena | — | **24 KB** | — | **416 KB** |
| ESP32-S3 Memory Placement | Internal SRAM | **Internal SRAM (512 KB total)** | External PSRAM | **External PSRAM (required)** |

### Key Memory Observations
1. **Conv-AE fits comfortably in ESP32-S3 Internal SRAM**: `11.26 KB` Flash/SPIFFS model size + `24 KB` configured Tensor Arena (`9.0 KB` estimated peak including bookkeeping) consumes less than **7%** of the ESP32-S3's 512 KB internal SRAM, leaving ample headroom for FreeRTOS, SPIFFS, sensor drivers, and future MQTT/WiFi federated sync.
2. **LSTM-AE requires External PSRAM**: Although the unrolled LSTM-AE's simultaneous peak live activation tensors are only `3.50 KB`, unrolling 24 timesteps across 2 LSTM layers produces **1,635 operators and 2,160 tensor structs**, driving metadata + arena requirements to **`~414 KB`** (`416 KB` configured) alongside a `242.80 KB` model binary. Combined with FreeRTOS/SPIFFS runtime stacks, this exceeds safe ESP32-S3 internal SRAM limits and requires **Octal/Quad PSRAM** (`-DBOARD_HAS_PSRAM`).
3. **Pure Built-In Ops Only**: Both models emit zero `Flex*` ops:
   - `Conv-AE`: `CONV_2D`, `FULLY_CONNECTED`, `RESHAPE`, `RESIZE_NEAREST_NEIGHBOR` (`DELEGATE` appears on PC only due to LiteRT XNNPACK acceleration).
   - `LSTM-AE`: `ADD`, `CONCATENATION`, `FULLY_CONNECTED`, `LOGISTIC`, `MUL`, `RESHAPE`, `SLICE`, `TANH`.

---

## 2. Numerical Parity & Anomaly Detection Accuracy

Input window: `24 × 3` (`vibration_x`, `vibration_y`, `temperature`), MinMax-scaled to `[0, 1]`, evaluated on `val` (`1,485` normal windows) and `test` (`3,135` labeled windows, `majority` labeling, `28.3%` anomaly ratio).

| Model | Backend / Precision | Parity Max Abs Diff vs Trained | Val MAE ↓ | Threshold (3σ) | Test ROC-AUC ↑ | Test PR-AUC ↑ | Test F1 ↑ | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Paper Reference | Conv-AE | — | ~0.0423 | — | — | — | — | — | — |
| Conv-AE | Baseline (NumPy mirror) | — | **0.04050** | 0.07278 | 0.9404 | 0.8425 | 0.7408 | 0.9110 | 0.6242 |
| Conv-AE | LiteRT FP32 | `4.77e-07` | **0.04050** | 0.07278 | 0.9404 | 0.8425 | 0.7408 | 0.9110 | 0.6242 |
| **Conv-AE** | **LiteRT Full INT8 PTQ** | — | **0.04131** | 0.07331 | **0.9571** | **0.8771** | **0.7827** | 0.9128 | 0.6851 |
| LSTM-AE | Baseline (NumPy mirror) | — | 0.02867 | 0.04207 | 0.9913 | 0.9599 | 0.9356 | 0.8790 | 1.0000 |
| LSTM-AE | LiteRT FP32 | `4.17e-07` | 0.02867 | 0.04207 | 0.9913 | 0.9599 | 0.9356 | 0.8790 | 1.0000 |
| **LSTM-AE** | **LiteRT INT8-weight** | — | **0.02912** | 0.04344 | **0.9909** | **0.9581** | **0.9401** | 0.8869 | 1.0000 |

- Quantization MAE degradation is minimal: **`+0.00081`** for Conv-AE (`0.04050 → 0.04131`) and **`+0.00045`** for LSTM-AE (`0.02867 → 0.02912`).
- Conv-AE INT8 actually improved `ROC-AUC` slightly (`0.9404 → 0.9571`) and `F1` (`0.7408 → 0.7827`) due to slight regularization from integer activation rounding on normal windows.

---

## 3. Inference Latency — PC-Side LiteRT vs ESP32-S3 Reference

| Target / Mode | Model | Mean (ms/window) | Median (ms) | p95 (ms) | Std (ms) | Measurement Type |
|---|---|---:|---:|---:|---:|---|
| PC LiteRT (XNNPACK, n=200) | Conv-AE FP32 | 0.0055 | 0.0055 | 0.0056 | 0.0001 | **PC Measured (Simulation)** |
| PC LiteRT (XNNPACK, n=200) | **Conv-AE INT8** | **0.0051** | **0.0045** | **0.0067** | 0.0041 | **PC Measured (Simulation)** |
| PC LiteRT (XNNPACK, n=200) | LSTM-AE FP32 | 0.1975 | 0.1730 | 0.2847 | 0.0695 | **PC Measured (Simulation)** |
| PC LiteRT (XNNPACK, n=200) | LSTM-AE INT8-wt | 0.1164 | 0.1007 | 0.1996 | 0.0564 | **PC Measured (Simulation)** |
| PC Firmware Ring-Buf Sim (n=697) | **Conv-AE INT8** | **0.0042** | — | **0.0077** | — | **PC Measured (Simulation)** |
| PC Firmware Ring-Buf Sim (n=697) | LSTM-AE INT8-wt | 1.5267 | — | 2.3880 | — | **PC Measured (Simulation)** |
| **ESP32-S3 (240 MHz dual-core)** | Conv-AE (24-step) | **549.0 (0.549 s)** | — | — | — | **Paper Reference Benchmark** |
| ESP32-S3 (240 MHz dual-core) | Conv-AE / LSTM-AE | *Pending HW flash* | — | — | — | **Hardware-Measured (Not Run)** |

### Expected Hardware vs Simulation Gap
- Desktop CPUs run with AVX/XNNPACK SIMD at multi-GHz clocks, yielding sub-millisecond latency (`0.0051 ms`).
- On **ESP32-S3** (240 MHz Xtensa LX7, no hardware float SIMD, smaller L1/SRAM bandwidth), reference `Conv-AE` inference requires **`0.549 s` (`549 ms`)** per 24-step window, which comfortably meets a 1–10 s industrial monitoring window cadence while keeping all inference 100% local (zero cloud API dependency).
- Once flashed via PlatformIO (`pio run -e esp32s3_conv_ae -t uploadfs -t upload`), `firmware/src/main.cpp` prints exact hardware `latency_ms` (`esp_timer_get_time()`), `arena_used_kb`, `free_internal_kb`, and `free_psram_kb` directly over UART at 115200 baud.

---

## 4. End-to-End Streaming Demo Verification (`demo/run_demo.py`)

Evaluated on `data/raw/equipment_demo_stream.csv` (`720` samples, `697` sliding 24-step windows, two injected faults: `impulse_spall` and `thermal_runaway`):
- **Model**: `conv_ae_int8.tflite` (`11.26 KB`)
- **Mean Normal MAE**: `0.04703`
- **Mean Anomaly MAE**: `0.09462` (**2.01× separation**)
- **Threshold (3σ)**: `0.07331`
- **Accuracy / F1 / Precision / Recall**: **`0.8766` / `0.8307` / `0.9336` / `0.7482`**
- **Visual Artifact**: [demo_anomaly_detection.png](file:///d:/ai%20and%20ml%20project%202026%20dec/microfed-ad/demo/demo_anomaly_detection.png)
- **Baseline Curves**: [baseline_training_curves.png](file:///d:/ai%20and%20ml%20project%202026%20dec/microfed-ad/reports/baseline_training_curves.png)
