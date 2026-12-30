"""Deterministic industrial equipment dataset generator for MicroFed-AD.

Generates physically grounded vibration and temperature time-series CSVs
simulating rotating bearing machinery across 5 heterogeneous operating regimes
(useful for non-IID federated learning experiments), plus labeled test faults:
  1. Impulse spalling (bearing inner/outer race localized defect)
  2. Broadband RMS increase (lubrication degradation / wear)
  3. Rotor imbalance (elevated 1x harmonic amplitude + phase shift)
  4. Thermal runaway (gradual bearing temperature rise)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

DEFAULT_SEED = 42
FEATURE_COLS = ["vibration_x", "vibration_y", "temperature"]


def _ar1_noise(rng: np.random.Generator, n: int, phi: float, sigma: float) -> np.ndarray:
    eps = rng.normal(0.0, sigma, size=n)
    out = np.empty(n, dtype=np.float64)
    out[0] = eps[0]
    scale = np.sqrt(max(1.0 - phi * phi, 1e-6))
    for i in range(1, n):
        out[i] = phi * out[i - 1] + scale * eps[i]
    return out


def generate_normal_regime(
    rng: np.random.Generator,
    n_steps: int,
    client_id: int,
    base_freq_hz: float,
    vib_scale: float,
    temp_base_c: float,
    temp_amp_c: float,
    noise_sigma: float = 0.085,
    dt: float = 0.1,
) -> pd.DataFrame:
    t = np.arange(n_steps, dtype=np.float64) * dt
    load = 1.0 + 0.10 * np.sin(2.0 * np.pi * t / (45.0 + 5.0 * client_id))
    # Deterministic sensor mounting phase per physical machine (shared across train/val/test)
    phase0 = 0.65 * client_id + 0.30
    omega = 2.0 * np.pi * base_freq_hz

    vib_x = (
        vib_scale * load * (
            0.55 * np.sin(omega * t + phase0)
            + 0.22 * np.sin(2.0 * omega * t + 0.5 * phase0)
            + 0.09 * np.sin(3.0 * omega * t + 1.1)
        )
        + _ar1_noise(rng, n_steps, phi=0.25, sigma=noise_sigma * vib_scale)
    )
    vib_y = (
        vib_scale * load * (
            0.50 * np.cos(omega * t + phase0 + 0.18)
            + 0.20 * np.cos(2.0 * omega * t + 0.3 * phase0)
            + 0.08 * np.sin(3.0 * omega * t + 0.4)
        )
        + _ar1_noise(rng, n_steps, phi=0.25, sigma=noise_sigma * vib_scale)
    )
    temp_c = (
        temp_base_c
        + temp_amp_c * np.sin(2.0 * np.pi * t / (120.0 + 11.0 * client_id) - 0.4)
        + 0.55 * (load - 1.0) * 6.0
        + _ar1_noise(rng, n_steps, phi=0.65, sigma=0.26)
    )

    return pd.DataFrame(
        {
            "timestamp": np.round(t, 3),
            "vibration_x": np.round(vib_x, 5),
            "vibration_y": np.round(vib_y, 5),
            "temperature": np.round(temp_c, 4),
            "label": 0,
            "fault_type": "normal",
            "client_id": client_id,
        }
    )


def inject_faults(
    df: pd.DataFrame,
    rng: np.random.Generator,
    segments: list[Tuple[int, int, str]],
) -> pd.DataFrame:
    out = df.copy()
    vx = out["vibration_x"].to_numpy(dtype=np.float64, copy=True)
    vy = out["vibration_y"].to_numpy(dtype=np.float64, copy=True)
    temp = out["temperature"].to_numpy(dtype=np.float64, copy=True)
    label = np.zeros(len(out), dtype=np.int64)
    fault_type = np.array(["normal"] * len(out), dtype=object)

    for start, end, kind in segments:
        start = max(0, start)
        end = min(len(out), end)
        length = end - start
        if length <= 0:
            continue
        ramp = np.linspace(0.25, 1.0, length)
        if kind == "impulse_spall":
            spikes = np.zeros(length)
            idx = np.arange(0, length, 5)
            spikes[idx] = rng.uniform(1.2, 1.85, size=len(idx)) * ramp[idx]
            spikes += rng.normal(0.0, 0.28, size=length) * ramp
            vx[start:end] += spikes
            vy[start:end] += 0.85 * np.roll(spikes, 1)
            temp[start:end] += 2.0 * ramp
        elif kind == "broadband_wear":
            vx[start:end] += rng.normal(0.0, 0.72, size=length) * ramp
            vy[start:end] += rng.normal(0.0, 0.68, size=length) * ramp
            temp[start:end] += 3.8 * ramp
        elif kind == "imbalance":
            local_t = np.arange(length, dtype=np.float64) * 0.1
            vx[start:end] += (1.05 * np.sin(2.0 * np.pi * 1.4 * local_t)) * ramp
            vy[start:end] += (0.92 * np.cos(2.0 * np.pi * 1.4 * local_t)) * ramp
            temp[start:end] += 2.2 * ramp
        elif kind == "thermal_runaway":
            vx[start:end] += rng.normal(0.0, 0.35, size=length) * (ramp ** 1.3)
            vy[start:end] += rng.normal(0.0, 0.32, size=length) * (ramp ** 1.3)
            temp[start:end] += 8.2 * (ramp ** 1.1)
        else:
            raise ValueError(f"Unknown fault type: {kind}")

        label[start:end] = 1
        fault_type[start:end] = kind

    out["vibration_x"] = np.round(vx, 5)
    out["vibration_y"] = np.round(vy, 5)
    out["temperature"] = np.round(temp, 4)
    out["label"] = label
    out["fault_type"] = fault_type
    return out


def generate_all(output_dir: Path, seed: int = DEFAULT_SEED) -> dict[str, Path]:
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    regimes = [
        (0, 1800, 1.25, 0.88, 41.5, 1.1),
        (1, 1500, 1.45, 1.00, 44.0, 1.4),
        (2, 2000, 1.10, 0.94, 46.5, 1.2),
        (3, 1400, 1.60, 1.10, 42.5, 1.6),
        (4, 1700, 1.35, 0.98, 48.0, 1.3),
    ]

    train_parts, val_parts = [], []
    for cid, n_tr, freq, vscale, tbase, tamp in regimes:
        tr_df = generate_normal_regime(rng, n_tr, cid, freq, vscale, tbase, tamp, noise_sigma=0.068)
        va_df = generate_normal_regime(rng, 320, cid, freq, vscale, tbase, tamp, noise_sigma=0.068)
        tr_df["split"] = "train"
        va_df["split"] = "val"
        train_parts.append(tr_df)
        val_parts.append(va_df)

    train_df = pd.concat(train_parts, ignore_index=True)
    val_df = pd.concat(val_parts, ignore_index=True)

    test_parts = []
    fault_plan = [
        [(200, 340, "impulse_spall")],
        [(180, 330, "broadband_wear")],
        [(210, 360, "imbalance")],
        [(170, 340, "thermal_runaway")],
        [(160, 290, "impulse_spall"), (420, 560, "thermal_runaway")],
    ]
    for (cid, _, freq, vscale, tbase, tamp), fseg in zip(regimes, fault_plan):
        raw_t = generate_normal_regime(rng, 650, cid, freq, vscale, tbase, tamp, noise_sigma=0.068)
        faulted = inject_faults(raw_t, rng, fseg)
        faulted["split"] = "test"
        test_parts.append(faulted)
    test_df = pd.concat(test_parts, ignore_index=True)

    demo_raw = generate_normal_regime(
        rng, 720, client_id=1, base_freq_hz=1.45, vib_scale=1.00,
        temp_base_c=44.0, temp_amp_c=1.3, noise_sigma=0.068,
    )
    demo_df = inject_faults(
        demo_raw, rng, segments=[(180, 310, "impulse_spall"), (460, 610, "thermal_runaway")]
    )
    demo_df["split"] = "demo"

    paths = {
        "train": output_dir / "equipment_normal_train.csv",
        "val": output_dir / "equipment_normal_val.csv",
        "test": output_dir / "equipment_test_mixed.csv",
        "demo": output_dir / "equipment_demo_stream.csv",
    }
    train_df.to_csv(paths["train"], index=False)
    val_df.to_csv(paths["val"], index=False)
    test_df.to_csv(paths["test"], index=False)
    demo_df.to_csv(paths["demo"], index=False)

    print(f"[DATA] Saved generated CSV datasets to: {output_dir}")
    for name, p in paths.items():
        df_tmp = pd.read_csv(p)
        print(f"  - {name:5s}: {p.name:30s} rows={len(df_tmp):5d}, anomaly_ratio={100.0 * df_tmp['label'].mean():5.2f}%")
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate MicroFed-AD industrial time-series CSV data.")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "raw")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_all(args.output_dir, seed=args.seed)
