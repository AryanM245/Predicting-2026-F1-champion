"""Predict F1 championship winners."""

from .model import evaluate, predict_champion, train_model

__all__ = ["train_model", "predict_champion", "evaluate"]
