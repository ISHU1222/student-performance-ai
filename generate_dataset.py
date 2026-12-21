import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 250

hours_studied = np.clip(rng.normal(5.5, 2.1, n), 0.5, 12.0).round(1)
attendance_pct = np.clip(rng.normal(81.0, 12.0, n), 40.0, 100.0).round(1)
previous_score = np.clip(rng.normal(68.0, 15.5, n), 25.0, 99.0).round(1)
sleep_hours = np.clip(rng.normal(7.1, 1.1, n), 3.5, 10.0).round(1)
practice_papers = np.clip(rng.poisson(4.5, n), 0, 15)

sleep_penalty = np.where(sleep_hours < 6.0, (6.0 - sleep_hours) * 2.4, 0.0)
sleep_fatigue = np.where(sleep_hours > 8.8, (sleep_hours - 8.8) * 1.5, 0.0)

latent_score = (
    0.42 * previous_score
    + 2.85 * hours_studied
    + 0.24 * attendance_pct
    + 1.15 * practice_papers
    + 0.015 * (hours_studied * attendance_pct)
    - sleep_penalty
    - sleep_fatigue
    + rng.normal(0.0, 3.4, n)
    + 6.5
)

final_score = np.clip(latent_score, 0.0, 100.0).round(1)

df = pd.DataFrame({
    "hours_studied": hours_studied,
    "attendance_pct": attendance_pct,
    "previous_score": previous_score,
    "sleep_hours": sleep_hours,
    "practice_papers": practice_papers,
    "final_score": final_score,
})

df.to_csv("student_performance.csv", index=False)
print(f"Generated student_performance.csv with {len(df)} rows.")