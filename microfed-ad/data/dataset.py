"""Data loading, normalization, windowing, and NASA IMS import utilities."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd

DEFAULT_FEATURE_COLS = ["vibration_x", "vibration_y", "temperature"]
META_COLS = {"timestamp", "time", "date", "label", "fault_type", "client_id", "split"}


@dataclass
class ScalerParams:
    feature_cols: list[str]
    data_min: list[float]
    data_max: list[float]
    window_size: int = 24
    eps: float = 1e-8

    def transform(self, values: np.ndarray) -> np.ndarray:
        mn = np.asarray(self.data_min, dtype=np.float32)
        mx = np.asarray(self.data_max, dtype=np.float32)
        scale = np.maximum(mx - mn, self.eps)
        return np.clip((values.astype(np.float32) - mn) / scale, 0.0, 1.0)

    def inverse_transform(self, scaled: np.ndarray) -> np.ndarray:
        mn = np.asarray(self.data_min, dtype=np.float32)
        mx = np.asarray(self.data_max, dtype=np.float32)
        scale = np.maximum(mx - mn, self.eps)
        return scaled.astype(np.float32) * scale + mn

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ScalerParams":
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def infer_feature_cols(df: pd.DataFrame, feature_cols: Optional[Sequence[str]] = None) -> list[str]:
    if feature_cols is not None:
        missing = [c for c in feature_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing feature columns in CSV: {missing}")
        return list(feature_cols)
    if all(c in df.columns for c in DEFAULT_FEATURE_COLS):
        return list(DEFAULT_FEATURE_COLS)
    inferred = [c for c in df.columns if c.lower() not in META_COLS and pd.api.types.is_numeric_dtype(df[c])]
    if not inferred:
        raise ValueError("Could not infer numeric sensor feature columns from CSV.")
    return inferred


def fit_minmax_scaler(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    window_size: int = 24,
    margin: float = 0.05,
) -> ScalerParams:
    arr = df[list(feature_cols)].to_numpy(dtype=np.float32)
    mn = arr.min(axis=0)
    mx = arr.max(axis=0)
    span = np.maximum(mx - mn, 1e-6)
    return ScalerParams(
        feature_cols=list(feature_cols),
        data_min=[float(x) for x in (mn - margin * span)],
        data_max=[float(x) for x in (mx + margin * span)],
        window_size=int(window_size),
    )


def create_windows(
    values: np.ndarray,
    window_size: int = 24,
    stride: int = 1,
    labels: Optional[np.ndarray] = None,
    label_mode: str = "any",
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    n_steps = values.shape[0]
    if n_steps < window_size:
        raise ValueError(f"Sequence length {n_steps} is shorter than window_size {window_size}.")
    starts = range(0, n_steps - window_size + 1, stride)
    windows = np.stack([values[s : s + window_size] for s in starts], axis=0).astype(np.float32)

    win_labels = None
    if labels is not None:
        if label_mode == "any":
            win_labels = np.array([1 if np.any(labels[s : s + window_size] > 0) else 0 for s in starts], dtype=np.int64)
        elif label_mode == "last":
            win_labels = np.array([int(labels[s + window_size - 1]) for s in starts], dtype=np.int64)
        elif label_mode == "majority":
            win_labels = np.array([1 if np.mean(labels[s : s + window_size] > 0) >= 0.5 else 0 for s in starts], dtype=np.int64)
        else:
            raise ValueError(f"Unsupported label_mode: {label_mode}")
    return windows, win_labels


def load_grouped_windows(
    csv_path: Path,
    scaler: ScalerParams,
    window_size: int = 24,
    stride: int = 1,
    normal_only: bool = False,
    group_col: str = "client_id",
    label_mode: str = "any",
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    df = pd.read_csv(csv_path)
    if normal_only and "label" in df.columns:
        df = df[df["label"] == 0].reset_index(drop=True)

    cols = scaler.feature_cols
    all_x, all_y, all_cid = [], [], []
    if group_col in df.columns:
        for cid, g in df.groupby(group_col, sort=True):
            scaled = scaler.transform(g[cols].to_numpy(dtype=np.float32))
            lbl = g["label"].to_numpy(dtype=np.int64) if "label" in g.columns else np.zeros(len(g), dtype=np.int64)
            xw, yw = create_windows(scaled, window_size=window_size, stride=stride, labels=lbl, label_mode=label_mode)
            all_x.append(xw)
            all_y.append(yw)
            all_cid.append(np.full(len(xw), int(cid), dtype=np.int64))
    else:
        scaled = scaler.transform(df[cols].to_numpy(dtype=np.float32))
        lbl = df["label"].to_numpy(dtype=np.int64) if "label" in df.columns else np.zeros(len(df), dtype=np.int64)
        xw, yw = create_windows(scaled, window_size=window_size, stride=stride, labels=lbl, label_mode=label_mode)
        all_x.append(xw)
        all_y.append(yw)
        all_cid.append(np.zeros(len(xw), dtype=np.int64))
    return np.concatenate(all_x, axis=0), np.concatenate(all_y, axis=0), np.concatenate(all_cid, axis=0)


def convert_nasa_ims_folder(ims_dir: Path, output_csv: Path, max_files: Optional[int] = None) -> Path:
    """Convert NASA IMS bearing ASCII snapshots into MicroFed-AD CSV format."""
    files = sorted([p for p in ims_dir.iterdir() if p.is_file()])
    if max_files is not None:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(f"No snapshot files found in {ims_dir}")
    rows = []
    for idx, fpath in enumerate(files):
        arr = np.loadtxt(fpath, delimiter="\t")
        if arr.ndim == 1:
            arr = arr[:, None]
        b1_rms = float(np.sqrt(np.mean(arr[:, 0] ** 2)))
        b2_rms = float(np.sqrt(np.mean(arr[:, 1] ** 2))) if arr.shape[1] > 1 else b1_rms
        energy = float(np.mean(np.abs(arr[:, 0])))
        rows.append({
            "timestamp": idx,
            "vibration_x": b1_rms,
            "vibration_y": b2_rms,
            "temperature": 40.0 + 30.0 * energy,
            "label": 0,
            "client_id": 0,
        })
    out_df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)
    print(f"[DATA] Converted {len(files)} NASA IMS snapshots -> {output_csv}")
    return output_csv
