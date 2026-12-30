"""Download script for the UCI AI4I 2020 Predictive Maintenance Dataset (ID: 601).

Usage:
    python data/download_data.py
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
)
OUTPUT_PATH = Path(__file__).resolve().parent / "ai4i2020.csv"


def download_dataset(url: str = DATASET_URL, output_path: Path = OUTPUT_PATH) -> Path:
    """Download ai4i2020.csv if it does not already exist locally."""
    if output_path.exists() and output_path.stat().st_size > 100_000:
        print(f"Dataset already present at {output_path} ({output_path.stat().st_size:,} bytes).")
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    print(f"Downloading UCI AI4I 2020 dataset from {url} ...")
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    output_path.write_bytes(data)
    print(f"Saved {len(data):,} bytes to {output_path}")
    return output_path


if __name__ == "__main__":
    download_dataset()
