# Predicting-2026-F1-champion

This repository now contains a complete starter project to **train and run a baseline machine-learning model** for forecasting the next Formula 1 world champion.

## What this project does

- Pulls historical final driver standings from the Ergast F1 API.
- Builds a supervised dataset where each row is a driver season and target is: *did this driver win the next season?*
- Trains a `RandomForestClassifier` baseline.
- Prints evaluation metrics.
- Predicts probabilities for the next season champion (for your target, use 2025 standings to estimate 2026).

## Project structure

```text
.
├── pyproject.toml
├── src/
│   └── f1champion/
│       ├── __init__.py
│       ├── cli.py
│       ├── data.py
│       └── model.py
└── tests/
    └── test_data_model.py
```

## 1) Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## 2) Train baseline model

```bash
f1champion train --start-year 2000 --end-year 2025
```

Artifacts generated:
- `data/historical_dataset.csv`
- `artifacts/f1_champion_model.pkl`

## 3) Predict 2026 champion probabilities

```bash
f1champion predict --model-path artifacts/f1_champion_model.pkl --latest-year 2025 --top-n 10
```

This command ranks drivers by estimated probability of becoming champion in 2026.

## How to improve accuracy (recommended next steps)

1. **Add richer features**
   - Qualifying pace trend
   - Reliability (DNFs / mechanical retirements)
   - Team budget and regulation adaptation proxy
   - Driver age/experience curve
2. **Use race-level data** instead of season summaries.
3. **Time-aware validation** (train on earlier seasons, validate on later seasons).
4. Compare multiple models (XGBoost, LightGBM, calibrated logistic regression).
5. Add uncertainty reporting (bootstrapping).

## Run tests

```bash
python -m unittest discover -s tests
```

## Notes

- This is a baseline model for experimentation, not a production betting model.
- The 2026 regulation changes make historical transfer imperfect; feature engineering is the key upgrade.
