from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

SCHEMA_VERSION = "2.0.0"
FEATURE_COLUMNS: List[str] = [
    "hours_studied",
    "attendance_pct",
    "previous_score",
    "sleep_hours",
    "practice_papers",
]
TARGET_COLUMN = "final_score"

HARD_BOUNDS: Dict[str, Tuple[float, float]] = {
    "hours_studied": (0.0, 16.0),
    "attendance_pct": (0.0, 100.0),
    "previous_score": (0.0, 100.0),
    "sleep_hours": (0.0, 14.0),
    "practice_papers": (0.0, 50.0),
    TARGET_COLUMN: (0.0, 100.0),
}


@dataclass(frozen=True)
class ContractResult:
    dataframe: pd.DataFrame
    dataset_hash: str
    audit: Dict[str, Any]


def compute_dataset_hash(df: pd.DataFrame) -> str:
    canonical = df[FEATURE_COLUMNS + [TARGET_COLUMN]].to_csv(index=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def validate_contract(df: pd.DataFrame, require_target: bool = True) -> ContractResult:
    required = FEATURE_COLUMNS + ([TARGET_COLUMN] if require_target else [])
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Schema v{SCHEMA_VERSION} violation: missing columns {missing}")

    work = df[required].copy()
    raw_rows = len(work)
    if raw_rows == 0:
        raise ValueError("Dataset is empty.")

    null_before = {c: int(pd.to_numeric(work[c], errors="coerce").isna().sum()) for c in required}
    for col in required:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    if require_target:
        work = work.dropna(subset=[TARGET_COLUMN]).copy()

    for col in required:
        low, high = HARD_BOUNDS[col]
        work[col] = work[col].clip(low, high)

    dupes = int(work.duplicated().sum())
    work = work.drop_duplicates().reset_index(drop=True)

    if require_target and len(work) < 20:
        raise ValueError(f"Insufficient valid rows after sanitization: {len(work)} (minimum 20).")

    audit = {
        "schema_version": SCHEMA_VERSION,
        "raw_rows": raw_rows,
        "valid_rows": len(work),
        "duplicates_removed": dupes,
        "null_counts_before_imputation": null_before,
        "completeness_pct": round((len(work) / max(raw_rows, 1)) * 100.0, 2),
    }
    return ContractResult(dataframe=work, dataset_hash=compute_dataset_hash(work), audit=audit)


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) == 0 or len(act) == 0:
        return 0.0
    edges = np.unique(np.percentile(exp, np.linspace(0, 100, bins + 1)))
    if len(edges) < 3:
        return 0.0
    exp_hist, _ = np.histogram(exp, bins=edges)
    act_hist, _ = np.histogram(act, bins=edges)
    exp_pct = np.clip(exp_hist / len(exp), 1e-4, None)
    act_pct = np.clip(act_hist / len(act), 1e-4, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))