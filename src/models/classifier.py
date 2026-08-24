"""
SmartHire — Resume Category Classifier
Trains and evaluates supervised classifiers on resume text.
"""

from pathlib import Path
from typing import Literal
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from src import config

ModelName = Literal["lr", "rf", "svm"]


def _make_estimator(model: ModelName):
    if model == "lr":
        return LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
            multi_class="auto",
        )
    elif model == "rf":
        return RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        )
    elif model == "svm":
        return LinearSVC(
            max_iter=2000,
            class_weight="balanced",
            C=1.0,
        )
    else:
        raise ValueError(f"Unknown model key '{model}'. Choose: lr | rf | svm")


def train_classifier(
    X_train: list[str] | pd.Series,
    y_train: list[str] | pd.Series,
    model: ModelName = "lr",
) -> Pipeline:
    """Fit a TF-IDF + classifier pipeline on resume text."""
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=30_000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            strip_accents="unicode",
            stop_words="english",
        )),
        ("clf", _make_estimator(model)),
    ])

    pipeline.fit(list(X_train), list(y_train))
    print(f"[train_classifier] Fitted {model.upper()} pipeline on {len(X_train):,} samples.")
    return pipeline


def evaluate_classifier(
    pipeline: Pipeline,
    X_test: list[str] | pd.Series,
    y_test: list[str] | pd.Series,
    plot: bool = True,
) -> float:
    """Evaluate pipeline and print classification metrics."""
    y_pred = pipeline.predict(list(X_test))

    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred, zero_division=0))

    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    print(f"Macro F1: {macro_f1:.4f}")

    if plot:
        labels = sorted(set(y_test) | set(y_pred))
        cm = confusion_matrix(y_test, y_pred, labels=labels)
        fig, ax = plt.subplots(figsize=(max(10, len(labels)), max(8, len(labels) - 2)))
        sns.heatmap(
            cm,
            xticklabels=labels,
            yticklabels=labels,
            annot=len(labels) <= 20,
            fmt="d",
            cmap="Blues",
            ax=ax,
            linewidths=0.4,
        )
        ax.set_title("Confusion Matrix — Resume Classifier")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        plt.tight_layout()
        fig_path = config.FIGURES_DIR / "classifier_confusion_matrix.png"
        plt.savefig(fig_path, dpi=120)
        plt.show()

    return macro_f1


def predict_category(resume_text: str, pipeline: Pipeline) -> tuple[str, dict[str, float]]:
    """Predict category label and probabilities for a resume."""
    label = pipeline.predict([resume_text])[0]
    clf = pipeline.named_steps["clf"]

    if hasattr(clf, "predict_proba"):
        proba = pipeline.predict_proba([resume_text])[0]
        classes = pipeline.classes_
        proba_dict = dict(zip(classes, proba.tolist()))
    else:
        scores = pipeline.decision_function([resume_text])[0]
        exp_s = np.exp(scores - scores.max())
        proba = exp_s / exp_s.sum()
        classes = pipeline.classes_
        proba_dict = dict(zip(classes, proba.tolist()))

    return label, proba_dict


def save_model(pipeline: Pipeline, path: Path | None = None) -> Path:
    """Save fitted pipeline to disk."""
    path = Path(path) if path else config.CLASSIFIER_PKL
    joblib.dump(pipeline, path)
    return path


def load_model(path: Path | None = None) -> Pipeline:
    """Load fitted pipeline from disk."""
    path = Path(path) if path else config.CLASSIFIER_PKL
    if not path.exists():
        raise FileNotFoundError(f"Classifier not found at {path}.")
    return joblib.load(path)


def split_data(
    df: pd.DataFrame,
    text_col: str,
    label_col: str,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Stratified train/test split helper."""
    return train_test_split(
        df[text_col],
        df[label_col],
        test_size=test_size,
        stratify=df[label_col],
        random_state=random_state,
    )
