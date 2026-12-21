from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_contract import FEATURE_COLUMNS, TARGET_COLUMN


@dataclass
class TrainingBundle:
    dataset_hash: str
    best_model_name: str
    pipeline: Pipeline
    leaderboard: pd.DataFrame
    importance_df: pd.DataFrame
    residuals_df: pd.DataFrame
    slice_metrics_df: pd.DataFrame
    conformal_q90: float
    metrics: Dict[str, float]
    baseline_quantiles: Dict[str, list[float]]


def _build_pipeline(estimator: Any) -> Pipeline:
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    pre = ColumnTransformer(transformers=[("num", num_pipe, FEATURE_COLUMNS)])
    return Pipeline(steps=[("preprocess", pre), ("model", estimator)])


def train_and_evaluate(df: pd.DataFrame, dataset_hash: str, seed: int = 42) -> TrainingBundle:
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed
    )

    candidates = {
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.05, max_leaf_nodes=23, min_samples_leaf=10, random_state=seed
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=350, max_depth=12, min_samples_leaf=3, random_state=seed, n_jobs=-1
        ),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=350, max_depth=14, min_samples_leaf=3, random_state=seed, n_jobs=-1
        ),
        "Ridge": Ridge(alpha=1.0),
    }

    n_splits = min(5, max(2, len(X_train) // 8))
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    rows = []
    fitted: Dict[str, Pipeline] = {}
    for name, est in candidates.items():
        pipe = _build_pipeline(est)
        cv_r2 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2")
        pipe.fit(X_train, y_train)
        preds = np.clip(pipe.predict(X_test), 0.0, 100.0)
        fitted[name] = pipe
        rows.append(
            {
                "Model": name,
                "CV R2 Mean": round(float(np.mean(cv_r2)), 4),
                "CV R2 Std": round(float(np.std(cv_r2)), 4),
                "Test R2": round(float(r2_score(y_test, preds)), 4),
                "Test MAE": round(float(mean_absolute_error(y_test, preds)), 3),
                "Test RMSE": round(float(np.sqrt(mean_squared_error(y_test, preds))), 3),
            }
        )

    leaderboard = (
        pd.DataFrame(rows)
        .sort_values(by=["CV R2 Mean", "Test RMSE"], ascending=[False, True])
        .reset_index(drop=True)
    )

    best_name = str(leaderboard.loc[0, "Model"])
    best_pipe = fitted[best_name]
    test_preds = np.clip(best_pipe.predict(X_test), 0.0, 100.0)
    abs_err = np.abs(y_test.to_numpy() - test_preds)
    conformal_q90 = float(np.percentile(abs_err, 90))

    residuals_df = pd.DataFrame(
        {
            "actual": y_test.to_numpy(),
            "predicted": test_preds,
            "residual": y_test.to_numpy() - test_preds,
            "abs_error": abs_err,
            "attendance_band": pd.cut(
                X_test["attendance_pct"], bins=[0, 75, 88, 100], labels=["<75%", "75-88%", ">88%"]
            ),
        }
    )

    slice_rows = []
    for band, grp in residuals_df.groupby("attendance_band", observed=False):
        if len(grp) > 0:
            slice_rows.append(
                {
                    "Cohort Slice (Attendance)": str(band),
                    "Samples": int(len(grp)),
                    "MAE": round(float(grp["abs_error"].mean()), 2),
                    "Mean Bias": round(float(grp["residual"].mean()), 2),
                }
            )
    slice_metrics_df = pd.DataFrame(slice_rows)

    perm = permutation_importance(
        best_pipe, X_test, y_test, n_repeats=10, random_state=seed, scoring="neg_mean_absolute_error"
    )
    importance_df = (
        pd.DataFrame({"feature": FEATURE_COLUMNS, "importance_mae": np.maximum(0.0, perm.importances_mean)})
        .sort_values("importance_mae", ascending=True)
        .reset_index(drop=True)
    )

    baseline_quantiles = {
        col: [float(v) for v in np.percentile(df[col], [0, 2, 25, 50, 75, 98, 100])]
        for col in FEATURE_COLUMNS
    }

    metrics = {
        "cv_r2": float(leaderboard.loc[0, "CV R2 Mean"]),
        "test_r2": float(r2_score(y_test, test_preds)),
        "test_mae": float(mean_absolute_error(y_test, test_preds)),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, test_preds))),
    }

    return TrainingBundle(
        dataset_hash=dataset_hash,
        best_model_name=best_name,
        pipeline=best_pipe,
        leaderboard=leaderboard,
        importance_df=importance_df,
        residuals_df=residuals_df,
        slice_metrics_df=slice_metrics_df,
        conformal_q90=conformal_q90,
        metrics=metrics,
        baseline_quantiles=baseline_quantiles,
    )


def log_run_to_sqlite(db_path: Path, bundle: TrainingBundle, rows_used: int, app_version: str) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS run_ledger (
                run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                app_version TEXT NOT NULL,
                dataset_hash TEXT NOT NULL,
                rows_used INTEGER NOT NULL,
                best_model TEXT NOT NULL,
                cv_r2 REAL NOT NULL,
                test_r2 REAL NOT NULL,
                test_mae REAL NOT NULL,
                test_rmse REAL NOT NULL,
                conformal_q90 REAL NOT NULL,
                metrics_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO run_ledger (
                timestamp_utc, app_version, dataset_hash, rows_used, best_model,
                cv_r2, test_r2, test_mae, test_rmse, conformal_q90, metrics_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                app_version,
                bundle.dataset_hash,
                rows_used,
                bundle.best_model_name,
                bundle.metrics["cv_r2"],
                bundle.metrics["test_r2"],
                bundle.metrics["test_mae"],
                bundle.metrics["test_rmse"],
                bundle.conformal_q90,
                json.dumps(bundle.metrics),
            ),
        )
        conn.commit()