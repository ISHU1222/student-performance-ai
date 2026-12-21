# Student Performance Intelligence Platform

Contract-validated supervised ML forecasting system built with Python, scikit-learn, and Streamlit.

## Structure
- `src/data_contract.py` — schema validation, bounds clipping, SHA-256 hashing, PSI drift
- `src/train.py` — deterministic cross-validated model benchmarking, conformal Q90, SQLite ledger
- `src/inference.py` — single and batch scoring with out-of-distribution abstention
- `tests/test_pipeline.py` — contract, training, inference, and drift unit tests
- `.github/workflows/ci.yml` — automated CI verification
- `app.py` — Streamlit presentation layer

## Local Verification
```bash
pip install -r requirements.txt
pip install -e . --no-build-isolation
pytest -v
streamlit run app.py