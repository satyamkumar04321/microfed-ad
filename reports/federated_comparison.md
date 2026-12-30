# MicroFed-AD — Federated Learning Comparison Report

Simulation across **4 heterogeneous industrial clients** partitioned by machine product quality tier (`L`/`M`/`H`) and ambient temperature regime (non-IID distribution). Each client trains strictly on its local normal data without sharing raw telemetry.

## Client Partitions (Non-IID)
- **Client 1 (L-Tier, Cooler):** 1102 normal windows (normalized mean air temp `0.253`)
- **Client 2 (L-Tier, Warmer):** 1109 normal windows (normalized mean air temp `0.607`)
- **Client 3 (M-Tier, Mixed):** 1161 normal windows (normalized mean air temp `0.441`)
- **Client 4 (H-Tier, Precision):** 387 normal windows (normalized mean air temp `0.405`)

## Strategy Comparison Results

| Strategy | Rounds | Clients | Final Val MAE | Best Val MAE | Final ROC-AUC | Final F1 | Key Config |
|---|---:|---:|---:|---:|---:|---:|---|
| **FedAvg** | 18 | 4 | 0.05341 | 0.05331 | 0.7582 | 0.4119 | standard weighted avg |
| **FedProx** | 18 | 4 | 0.06576 | 0.06576 | 0.8202 | 0.5128 | mu=0.05 |
| **FedNAG** | 18 | 4 | 0.04860 | 0.04860 | 0.7771 | 0.4305 | beta=0.6, lr_s=1.0 |

![Federated Comparison](federated_comparison.png)

## Conclusion
FedProx/FedNAG typically outperform FedAvg under non-IID client distributions by reducing client drift (FedProx) or accelerating server-side momentum convergence (FedNAG).
