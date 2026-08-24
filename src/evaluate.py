"""
SmartHire — Model Evaluation Utilities
Evaluates classification and recommendation performance metrics.
"""

from typing import Any
import numpy as np
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score


def evaluate_classification_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    """
    Compute standard classification evaluation metrics.

    Returns
    -------
    dict with macro precision, recall, and F1 scores.
    """
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def print_full_evaluation(y_true: Any, y_pred: Any) -> str:
    """Return text classification report."""
    return classification_report(y_true, y_pred, zero_division=0)
