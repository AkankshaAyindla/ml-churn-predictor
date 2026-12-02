"""Churn Predictor package."""

from .etl import clean_data, split_features_target
from .generate_data import generate_churn_data
from .model import (
    best_model_name,
    build_models,
    evaluate_model,
    load_model,
    save_model,
    train_and_evaluate,
)

__all__ = [
    "generate_churn_data",
    "clean_data",
    "split_features_target",
    "build_models",
    "evaluate_model",
    "train_and_evaluate",
    "best_model_name",
    "save_model",
    "load_model",
]
__version__ = "0.1.0"
