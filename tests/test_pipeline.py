import numpy as np
import pandas as pd
import pytest

from src.data_contract import FEATURE_COLUMNS, TARGET_COLUMN, compute_psi, validate_contract
from src.inference import score_batch, score_single
from src.train import train_and_evaluate


def _sample_df(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    hours = rng.uniform(1.0, 10.0, n)
    att = rng.uniform(50.0, 100.0, n)
    prev = rng.uniform(35.0, 95.0, n)
    sleep = rng.uniform(5.0, 9.0, n)
    papers = rng.integers(0, 12, n)
    score = np.clip(0.45 * prev + 2.5 * hours + 0.2 * att + 1.0 * papers + rng.normal(0, 2.0, n), 0, 100)
    return pd.DataFrame(
        {
            "hours_studied": hours,
            "attendance_pct": att,
            "previous_score": prev,
            "sleep_hours": sleep,
            "practice_papers": papers,
            TARGET_COLUMN: score,
        }
    )


def test_contract_rejects_missing_columns():
    df = _sample_df(30).drop(columns=["attendance_pct"])
    with pytest.raises(ValueError, match="missing columns"):
        validate_contract(df)


def test_train_and_inference_bounds():
    contract = validate_contract(_sample_df(120))
    bundle = train_and_evaluate(contract.dataframe, contract.dataset_hash, seed=42)
    assert bundle.metrics["test_r2"] > 0.7

    res = score_single(
        bundle,
        {
            "hours_studied": 6.0,
            "attendance_pct": 85.0,
            "previous_score": 75.0,
            "sleep_hours": 7.5,
            "practice_papers": 5.0,
        },
    )
    assert 0.0 <= res.lower_bound <= res.score <= res.upper_bound <= 100.0

    batch_out = score_batch(bundle, contract.dataframe[FEATURE_COLUMNS].head(10))
    assert len(batch_out) == 10
    assert {"predicted_score", "conformal_low", "conformal_high"}.issubset(batch_out.columns)


def test_psi_detects_shift():
    base = np.linspace(50, 90, 200)
    shifted = np.linspace(10, 40, 200)
    assert compute_psi(base, base) < 0.05
    assert compute_psi(base, shifted) > 0.25
