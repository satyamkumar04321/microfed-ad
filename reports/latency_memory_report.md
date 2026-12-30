# MicroFed-AD — Latency, Memory & ESP32-S3 Budget Report

> **Verification Status:** Inference verified on PC using TFLite Micro interpreter (`ai-edge-litert`); ESP32-S3 hardware deployment is future work. Model size and Tensor Arena usage are within ESP32-S3's 512KB SRAM budget.
>
> **Important:** Measured on PC using TFLite Micro interpreter; hardware latency will differ.

## Environment
- **Runtime:** `Google ai-edge-litert (TFLite Python Interpreter)`
- **Host:** `Windows 11 (AMD64), Python 3.14.6`
- **Window Shape:** `24 steps × 5 sensors`

## Quantized INT8 Model Summary (PC-Simulated TFLite Micro)

| Metric | Conv-AE (INT8) | LSTM-AE (INT8) |
|---|---:|---:|
| Model File Size (KB) | 4.99 | 119.67 |
| Estimated Tensor Arena (KB) | 9.69 | 8.58 |
| System Overhead Margin (KB) | 120.00 | 120.00 |
| **Total Estimated SRAM (KB)** | **134.68** | **248.25** |
| ESP32-S3 SRAM Budget (KB) | 512.00 | 512.00 |
| Remaining SRAM Headroom (KB) | 377.32 | 263.75 |
| SRAM Utilization (%) | 26.3% | 48.5% |
| Fits Within 512 KB? | **YES** | **YES** |
| PC Mean Latency (ms / window) | 0.0096 | 0.0418 |
| PC P95 Latency (ms / window) | 0.0158 | 0.0762 |
| PC Peak Python Memory (KB) | 180.50 | 172.82 |
| Test ROC-AUC (Last-Step MAE) | 0.7804 | 0.8251 |

## Reference Hardware Comparison
- **Reference paper ESP32-S3 Conv-AE latency:** `0.549 s` (`549.0 ms`) per 24-step window.
- **PC-measured Conv-AE INT8 latency:** `0.0096 ms` per 24-step window (measured on desktop CPU via `ai-edge-litert`, NOT directly comparable to 240 MHz Xtensa LX7 microcontroller latency).

## FP32 vs INT8 Quantization Comparison

| Model | Precision | Size (KB) | Tensor Arena (KB) | Total SRAM Est. (KB) | Fits 512 KB? | PC Latency (ms) | Val MAE |
|---|---|---:|---:|---:|:---:|---:|---:|
| Conv-AE | FP32 | 6.96 | 16.75 | 143.71 | Yes | 0.0071 | 0.05070 |
| Conv-AE | INT8 | 4.99 | 9.69 | 134.68 | Yes | 0.0062 | 0.05087 |
| LSTM-AE | FP32 | 94.22 | 10.31 | 224.53 | Yes | 0.0294 | 0.06094 |
| LSTM-AE | INT8 | 119.67 | 8.58 | 248.25 | Yes | 0.0463 | 0.06569 |

## ESP32-S3 512 KB SRAM Calculation
```text
Conv-AE INT8: 4.99 KB (model) + 9.69 KB (Tensor Arena) + 120.00 KB (RTOS/runtime margin) = 134.68 KB <= 512.00 KB  (margin: 377.32 KB)
LSTM-AE INT8: 119.67 KB (model) + 8.58 KB (Tensor Arena) + 120.00 KB (RTOS/runtime margin) = 248.25 KB <= 512.00 KB  (margin: 263.75 KB)
```
