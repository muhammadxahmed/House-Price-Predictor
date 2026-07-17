# Project 2 — House Price Predictor (Scikit-Learn)

## Setup in VS Code
```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python train.py
streamlit run app.py
```

## Files
- `train.py` — trains RandomForestRegressor on California Housing dataset, saves `house_price_model.joblib`
- `app.py` — Streamlit GUI, loads model, predicts price from user inputs
- `requirements.txt`

## Notes
- Dataset auto-downloads on first `train.py` run (small, ~1MB, one time).
- `house_price_model.joblib` and `feature_names.joblib` are created after training — needed for `app.py` to run.
- Add a `.gitignore` before pushing to GitHub: ignore `venv/`, `__pycache__/`, `*.joblib` (regenerate via `train.py` instead of committing large model files).
