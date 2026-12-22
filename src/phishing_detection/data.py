from __future__ import annotations

import json
import logging
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from .config import DATASET_FILENAME, TARGET_COLUMN, UCI_DATASET_ZIP_URL

LOGGER = logging.getLogger(__name__)


def download_dataset(destination: str | Path) -> Path:
    """Download the official UCI dataset archive and extract its CSV file."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        LOGGER.info("Dataset already exists: %s", destination)
        return destination

    archive_path = destination.parent / "phiusiil_dataset.zip"
    LOGGER.info("Downloading PhiUSIIL from the UCI Machine Learning Repository")
    request = urllib.request.Request(
        UCI_DATASET_ZIP_URL,
        headers={"User-Agent": "phishing-url-detection-ml/1.0"},
    )
    with urllib.request.urlopen(request, timeout=90) as response, archive_path.open("wb") as out:
        out.write(response.read())

    with zipfile.ZipFile(archive_path) as archive:
        csv_members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not csv_members:
            raise RuntimeError("The UCI archive did not contain a CSV file.")
        preferred = next(
            (name for name in csv_members if Path(name).name == DATASET_FILENAME),
            csv_members[0],
        )
        with archive.open(preferred) as source, destination.open("wb") as target:
            target.write(source.read())

    archive_path.unlink(missing_ok=True)
    LOGGER.info("Dataset saved to %s", destination)
    return destination


def load_dataset(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python main.py --download` or pass --data."
        )
    frame = pd.read_csv(path, low_memory=False)
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"Required target column '{TARGET_COLUMN}' is missing.")
    if frame[TARGET_COLUMN].isna().any():
        raise ValueError("The target column contains missing values.")
    unexpected = set(frame[TARGET_COLUMN].unique()) - {0, 1}
    if unexpected:
        raise ValueError(f"Unexpected target labels: {sorted(unexpected)}")
    return frame


def build_target(frame: pd.DataFrame) -> pd.Series:
    """Map UCI labels to phishing=1 and legitimate=0."""
    return (frame[TARGET_COLUMN].astype(int) == 0).astype("int8").rename("phishing")


def audit_dataset(frame: pd.DataFrame) -> dict:
    target_counts = frame[TARGET_COLUMN].value_counts().sort_index().to_dict()
    audit = {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "column_names": frame.columns.tolist(),
        "missing_cells": int(frame.isna().sum().sum()),
        "columns_with_missing_values": {
            str(k): int(v) for k, v in frame.isna().sum().items() if v > 0
        },
        "exact_duplicate_rows": int(frame.duplicated().sum()),
        "duplicate_url_rows": (
            int(frame["URL"].duplicated().sum()) if "URL" in frame.columns else None
        ),
        "duplicate_domain_rows": (
            int(frame["Domain"].duplicated().sum()) if "Domain" in frame.columns else None
        ),
        "original_label_counts": {str(k): int(v) for k, v in target_counts.items()},
        "label_semantics": {"0": "phishing", "1": "legitimate"},
    }

    if "URLSimilarityIndex" in frame.columns:
        similarity_counts = pd.crosstab(
            frame[TARGET_COLUMN], frame["URLSimilarityIndex"].eq(100)
        )
        audit["url_similarity_index_equal_100_by_original_label"] = {
            str(label): {
                str(bool(flag)): int(count)
                for flag, count in row.items()
            }
            for label, row in similarity_counts.iterrows()
        }

    return audit


def write_json(data: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
