from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

from src.data_contract import FEATURE_COLUMNS
from src.train import TrainingBundle


@dataclass(frozen=True)
class PredictionResult:
    score: float
    lower_bound: float
    upper_bound: float
    abstain: bool
    ood_features: List[str]


def score_single(bundle: TrainingBundle, sample: Dict[str, float]) -> PredictionResult:
    frame = pd.DataFrame([{c: float(sample[c]) for c in FEATURE_COLUMNS}])
    pred = float(np.clip(bundle.pipeline.predict(frame)[0], 0.0, 100.0))
    low = float(np.clip(pred - bundle.conformal_q90, 0.0, 100.0))
    high = float(np.clip(pred + bundle.conformal_q90, 0.0, 100.0))

    ood_features: List[str] = []
    for col in FEATURE_COLUMNS:
        q_low, q_high = bundle.baseline_quantiles[col][1], bundle.baseline_quantiles[col][5]
        if frame.loc[0, col] < q_low or frame.loc[0, col] > q_high:
            ood_features.append(col)

    return PredictionResult(
        score=pred,
        lower_bound=low,
        upper_bound=high,
        abstain=len(ood_features) >= 2,
        ood_features=ood_features,
    )


def score_batch(bundle: TrainingBundle, df: pd.DataFrame) -> pd.DataFrame:
    preds = np.clip(bundle.pipeline.predict(df[FEATURE_COLUMNS]), 0.0, 100.0)
    out = df.copy()
    out["predicted_score"] = np.round(preds, 1)
    out["conformal_low"] = np.round(np.clip(preds - bundle.conformal_q90, 0.0, 100.0), 1)
    out["conformal_high"] = np.round(np.clip(preds + bundle.conformal_q90, 0.0, 100.0), 1)
    return out