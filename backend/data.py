"""CSV loading for the bundled cohort datasets."""

from __future__ import annotations

import os

import pandas as pd

DATA_FILES = {
    "data2": "Data2_19a75953.csv",
    "data1": "Data1_a59f935b.csv",
}

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "public", "assets", "aistudio")

_EMPTY_TOKENS = {"", "nan", "null"}


def load_raw_rows(dataset_id: str):
    """Load a CSV as a list of lowercase-keyed string rows.

    Mirrors the original browser parser: lowercase headers, drop any row that
    contains an empty / NaN / null cell.
    """
    if dataset_id not in DATA_FILES:
        raise ValueError(f"Unknown dataset id: {dataset_id}")

    path = os.path.join(DATA_DIR, DATA_FILES[dataset_id])
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.columns = [str(c).strip().lower() for c in df.columns]

    lowered = df.apply(lambda col: col.astype(str).str.strip().str.lower())
    bad_mask = lowered.isin(_EMPTY_TOKENS).any(axis=1)
    df = df[~bad_mask]

    return df.to_dict(orient="records")
