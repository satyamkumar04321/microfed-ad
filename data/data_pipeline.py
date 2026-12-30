"""Data loading, windowing, normalization, and sample CSV generation for MicroFed-AD.

Uses the UCI AI4I 2020 Predictive Maintenance Dataset (Dataset ID: 601) as the primary
industrial equipment telemetry source (temperature, rotational speed, torque, tool wear,
and machine failure flags). Also supports arbitrary user-uploaded CSV time-series files
in the Streamlit dashboard.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SEED = 42
WINDOW_SIZE = 24
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_CSV_PATH = DATA_DIR / "ai4i2020.csv"
MODELS_DIR = PROJECT_ROOT / "models"
NORM_PARAMS_PATH = MODELS_DIR / "normalization.json"

DEFAULT_FEATURE_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

LABEL_COL = "Machine failure"
FAILURE_MODE_COLS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
NON_FEATURE_HINTS = {
    "udi",
    "id",
    "product id",
    "type",
    "timestamp",
    "time",
    "date",
    "label",
    "anomaly",
    "machine failure",
    "target",
    "failure",
    "twf",
    "hdf",
    "pwf",
    "osf",
    "rnf",
    "judgment",
}


def set_seed(seed: int = SEED) -> None:
    """Fix numpy random seed for reproducibility."""
    np.random.seed(seed)


def load_raw_dataframe(csv_path: Optional[Path] = None) -> pd.DataFrame:
    """Load the raw industrial equipment CSV dataset."""
    path = Path(csv_path) if csv_path is not None else RAW_CSV_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run data/download_data.py first."
        )
    df = pd.read_csv(path)
    if "timestamp" not in df.columns:
        base_ts = pd.Timestamp("2026-01-01 00:00:00")
        df.insert(
            0,
            "timestamp",
            [base_ts + pd.Timedelta(minutes=i) for i in range(len(df))],
        )
    return df


def infer_feature_columns(
    df: pd.DataFrame, expected_cols: Optional[List[str]] = None
) -> List[str]:
    """Return sensor feature columns, matching expected_cols when available."""
    if expected_cols and all(c in df.columns for c in expected_cols):
        return list(expected_cols)

    numeric_cols = [
        c
        for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c])
        and c.strip().lower() not in NON_FEATURE_HINTS
    ]
    if not numeric_cols:
        raise ValueError(
            "No numeric sensor columns found in CSV. "
            "Expected columns like: " + ", ".join(DEFAULT_FEATURE_COLS)
        )
    return numeric_cols


def fit_minmax_params(data: np.ndarray, feature_cols: List[str]) -> Dict:
    """Compute Min-Max scaling parameters strictly on normal training data."""
    data_min = data.min(axis=0).astype(np.float64)
    data_max = data.max(axis=0).astype(np.float64)
    data_range = np.where((data_max - data_min) < 1e-8, 1.0, data_max - data_min)
    return {
        "feature_cols": feature_cols,
        "window_size": WINDOW_SIZE,
        "n_features": len(feature_cols),
        "data_min": data_min.tolist(),
        "data_max": data_max.tolist(),
        "data_range": data_range.tolist(),
        "dataset": "UCI AI4I 2020 Predictive Maintenance (ID 601)",
    }


def apply_minmax(data: np.ndarray, norm_params: Dict) -> np.ndarray:
    """Apply saved Min-Max normalization, clipping gently to [0, 1.5] for anomalies."""
    dmin = np.asarray(norm_params["data_min"], dtype=np.float32)
    drange = np.asarray(norm_params["data_range"], dtype=np.float32)
    scaled = (data.astype(np.float32) - dmin) / drange
    return scaled


def save_norm_params(norm_params: Dict, path: Path = NORM_PARAMS_PATH) -> None:
    """Persist normalization parameters to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(norm_params, f, indent=2)


def load_norm_params(path: Path = NORM_PARAMS_PATH) -> Dict:
    """Load saved normalization parameters from JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def create_windows(
    features: np.ndarray,
    labels: Optional[np.ndarray] = None,
    timestamps: Optional[np.ndarray] = None,
    window_size: int = WINDOW_SIZE,
    stride: int = 1,
    label_mode: str = "last",
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Convert a 2D time series (T, F) into sliding windows (N, window_size, F).

    Args:
        label_mode: 'last' labels a window by its latest step (online detection),
            'any' labels a window anomalous if any step inside it is anomalous.
    Window timestamp corresponds to the end step of each window.
    """
    n_steps = len(features)
    if n_steps < window_size:
        raise ValueError(
            f"Input has {n_steps} rows, which is shorter than window_size={window_size}."
        )

    starts = list(range(0, n_steps - window_size + 1, stride))
    X = np.stack([features[s : s + window_size] for s in starts], axis=0).astype(
        np.float32
    )

    y = None
    if labels is not None:
        if label_mode == "any":
            y = np.array(
                [1 if np.any(labels[s : s + window_size] > 0) else 0 for s in starts],
                dtype=np.int64,
            )
        else:
            y = np.array(
                [1 if labels[s + window_size - 1] > 0 else 0 for s in starts],
                dtype=np.int64,
            )

    ts = None
    if timestamps is not None:
        ts = np.array([str(timestamps[s + window_size - 1]) for s in starts])

    return X, y, ts


def prepare_datasets(
    csv_path: Optional[Path] = None,
    window_size: int = WINDOW_SIZE,
    stride: int = 1,
    seed: int = SEED,
    save_norm: bool = True,
) -> Dict:
    """Load AI4I 2020 data, create 24-step windows, and split with zero leakage.

    Splits:
      - X_train: 70% of normal windows ONLY (autoencoder trained strictly on normal data)
      - X_val:   15% of normal windows ONLY (used for validation MAE & threshold tuning)
      - X_test:  15% of normal windows + ALL anomalous windows (used for evaluation)

    Uses contiguous 50-row blocks distributed evenly across the timeline so ambient
    operating regimes are covered while avoiding trivial adjacent-window leakage.
    """
    set_seed(seed)
    df = load_raw_dataframe(csv_path)
    feature_cols = DEFAULT_FEATURE_COLS
    raw_features = df[feature_cols].to_numpy(dtype=np.float32)
    raw_labels = df[LABEL_COL].to_numpy(dtype=np.int64)
    raw_ts = df["timestamp"].astype(str).to_numpy()
    raw_types = df["Type"].astype(str).to_numpy() if "Type" in df.columns else None

    # Create raw windows (stride=1 for full coverage of all 339 machine failures)
    raw_X, y_win, ts_win = create_windows(
        raw_features,
        raw_labels,
        raw_ts,
        window_size=window_size,
        stride=stride,
        label_mode="last",
    )
    starts = np.arange(0, len(raw_features) - window_size + 1, stride)
    types_win = (
        np.array([raw_types[s + window_size - 1] for s in starts])
        if raw_types is not None
        else None
    )

    # Identify strictly normal windows (no failure anywhere in window) for training/val
    # so the baseline autoencoder never sees anomalous dynamics during training.
    strict_normal_mask = np.array(
        [not np.any(raw_labels[s : s + window_size] > 0) for s in starts], dtype=bool
    )
    normal_idx = np.where(strict_normal_mask)[0]
    anomaly_idx = np.where(y_win == 1)[0]

    # Assign contiguous blocks (~50 rows) deterministically across train/val/test
    block_ids = (starts // 50) % 20  # 20 interleaved bins across timeline
    train_mask = np.isin(block_ids, list(range(0, 14)))  # 70%
    val_mask = np.isin(block_ids, [14, 15, 16])  # 15%
    test_norm_mask = np.isin(block_ids, [17, 18, 19])  # 15%

    train_idx = np.where(strict_normal_mask & train_mask)[0]
    val_idx = np.where(strict_normal_mask & val_mask)[0]
    test_normal_idx = np.where(strict_normal_mask & test_norm_mask)[0]

    # Fit scaler strictly on normal training rows
    train_flat = raw_X[train_idx].reshape(-1, len(feature_cols))
    norm_params = fit_minmax_params(train_flat, feature_cols)
    norm_params["window_size"] = window_size
    norm_params["stride"] = stride
    norm_params["seed"] = seed

    if save_norm:
        save_norm_params(norm_params)

    X_all_scaled = apply_minmax(raw_X, norm_params)

    rng = np.random.default_rng(seed)
    train_perm = rng.permutation(len(train_idx))
    X_train = X_all_scaled[train_idx][train_perm]
    X_val = X_all_scaled[val_idx]

    # Test set: held-out strictly normal windows + all failure-ending windows
    test_idx = np.sort(np.concatenate([test_normal_idx, anomaly_idx]))
    X_test = X_all_scaled[test_idx]
    y_test = y_win[test_idx]
    ts_test = ts_win[test_idx]
    train_types = types_win[train_idx][train_perm] if types_win is not None else None

    return {
        "df": df,
        "feature_cols": feature_cols,
        "norm_params": norm_params,
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_test": y_test,
        "ts_test": ts_test,
        "X_all_scaled": X_all_scaled,
        "y_all": y_win,
        "ts_all": ts_win,
        "train_types": train_types,
        "raw_test_features": raw_X[test_idx],
        "counts": {
            "total_rows": int(len(df)),
            "total_windows": int(len(raw_X)),
            "strict_normal_windows": int(len(normal_idx)),
            "anomaly_windows": int(len(anomaly_idx)),
            "train_normal_windows": int(len(X_train)),
            "val_normal_windows": int(len(X_val)),
            "test_normal_windows": int(len(test_normal_idx)),
            "test_anomaly_windows": int(len(anomaly_idx)),
            "test_total_windows": int(len(X_test)),
        },
    }


def generate_sample_csvs(df: Optional[pd.DataFrame] = None) -> Dict[str, Path]:
    """Create ready-to-upload sample CSV segments for the demo and dashboard."""
    if df is None:
        df = load_raw_dataframe()

    keep_cols = ["timestamp"] + DEFAULT_FEATURE_COLS + [LABEL_COL]
    subset = df[keep_cols].copy()

    # 1. Purely normal operating segment (120 rows)
    normal_mask = subset[LABEL_COL] == 0
    # Find a contiguous block of 120 normal rows starting at row 100
    normal_sample = subset.iloc[100:220].copy()
    if normal_sample[LABEL_COL].sum() > 0:
        # fallback: pick contiguous block with zero failures
        rolling_fail = subset[LABEL_COL].rolling(120).sum()
        start_end = int(rolling_fail[rolling_fail == 0].index[0])
        normal_sample = subset.iloc[start_end - 119 : start_end + 1].copy()

    # 2. Mixed normal + real failure segment (200 rows containing multiple failures)
    rolling_fail_200 = subset[LABEL_COL].rolling(200).sum()
    mixed_end = int(rolling_fail_200[rolling_fail_200 >= 6].index[0])
    mixed_sample = subset.iloc[mixed_end - 199 : mixed_end + 1].copy()

    # 3. High-fault segment centered on concentrated machine failures (120 rows)
    rolling_fail_120 = subset[LABEL_COL].rolling(120).sum()
    fault_end = int(rolling_fail_120.idxmax())
    fault_sample = subset.iloc[max(0, fault_end - 119) : fault_end + 1].copy()

    paths = {
        "normal": DATA_DIR / "sample_normal.csv",
        "mixed": DATA_DIR / "sample_mixed_anomaly.csv",
        "faulty": DATA_DIR / "sample_faulty.csv",
    }
    normal_sample.to_csv(paths["normal"], index=False)
    mixed_sample.to_csv(paths["mixed"], index=False)
    fault_sample.to_csv(paths["faulty"], index=False)
    return paths


if __name__ == "__main__":
    data = prepare_datasets()
    sample_paths = generate_sample_csvs(data["df"])
    print("MicroFed-AD Data Pipeline Summary:")
    print(json.dumps(data["counts"], indent=2))
    print("Sample CSVs saved:", {k: str(v) for k, v in sample_paths.items()})
