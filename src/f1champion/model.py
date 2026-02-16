from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

FEATURE_COLUMNS = ["constructor", "position", "points", "wins", "points_per_win", "top3_last_season"]
TARGET_COLUMN = "is_next_year_champion"


@dataclass
class TrainingResult:
    pipeline: Pipeline
    report: str
    roc_auc: float


def _build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["constructor"]),
            (
                "num",
                "passthrough",
                ["position", "points", "wins", "points_per_win", "top3_last_season"],
            ),
        ]
    )

    model = RandomForestClassifier(
        n_estimators=400,
        max_depth=8,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
    )

    return Pipeline(steps=[("pre", preprocessor), ("model", model)])


def train_model(dataset: pd.DataFrame) -> TrainingResult:
    X = dataset[FEATURE_COLUMNS]
    y = dataset[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    pipeline = _build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    report = classification_report(y_test, y_pred, digits=3)
    roc_auc = roc_auc_score(y_test, y_proba)

    return TrainingResult(pipeline=pipeline, report=report, roc_auc=float(roc_auc))


def predict_champion(model: Pipeline, upcoming_grid: pd.DataFrame) -> pd.DataFrame:
    scoring = upcoming_grid[["driver_name", "constructor"] + FEATURE_COLUMNS[1:]].copy()
    scoring["champion_probability"] = model.predict_proba(scoring[FEATURE_COLUMNS])[:, 1]
    return scoring.sort_values("champion_probability", ascending=False).reset_index(drop=True)


def evaluate(training_result: TrainingResult) -> str:
    return (
        "Model evaluation:\n"
        f"ROC-AUC: {training_result.roc_auc:.3f}\n\n"
        f"Classification report:\n{training_result.report}"
    )
