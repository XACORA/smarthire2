"""
SmartHire — Candidate Fit & Shortlisting Predictor
Trains Gradient Boosting model predicting match score and shortlist suitability.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.feature_extraction.text import TfidfVectorizer

from src import config
from src.features.match_features import compute_match_features

FEATURE_NAMES = [
    "tfidf_cosine_sim",
    "skill_overlap_ratio",
    "skill_count_resume",
    "skill_count_job",
    "text_len_ratio",
    "title_overlap_flag",
]


def train_fit_predictor(
    X_features: pd.DataFrame | np.ndarray,
    y_scores: pd.Series | np.ndarray,
) -> GradientBoostingRegressor:
    """Train Gradient Boosting regressor on candidate match features."""
    model = GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.08,
        max_depth=4,
        random_state=42,
    )
    model.fit(X_features, y_scores)

    y_pred = model.predict(X_features)
    rmse = np.sqrt(mean_squared_error(y_scores, y_pred))
    r2 = r2_score(y_scores, y_pred)
    print(f"[train_fit_predictor] Train RMSE: {rmse:.4f} | R²: {r2:.4f}")

    return model


def predict_candidate_fit(
    resume_text: str,
    resume_skills: set[str] | list[str] | str,
    job_text: str,
    job_skills: set[str] | list[str] | str,
    vectorizer: TfidfVectorizer,
    fit_model: GradientBoostingRegressor,
    shortlist_threshold: float = 0.65,
) -> dict:
    """Predict match score and shortlisting decision for candidate vs job."""
    feat_dict = compute_match_features(
        resume_text=resume_text,
        resume_skills=resume_skills,
        job_text=job_text,
        job_skills=job_skills,
        vectorizer=vectorizer,
    )

    X_sample = pd.DataFrame([feat_dict])[FEATURE_NAMES]
    pred_raw = float(fit_model.predict(X_sample)[0])
    pred_score = float(np.clip(pred_raw, 0.0, 1.0))
    is_shortlisted = pred_score >= shortlist_threshold

    importances = dict(zip(FEATURE_NAMES, fit_model.feature_importances_.tolist()))

    return {
        "predicted_score": round(pred_score, 4),
        "shortlisted": is_shortlisted,
        "decision": "Shortlisted ✅" if is_shortlisted else "Needs Upskilling ⚠️",
        "features": feat_dict,
        "feature_importance": importances,
    }


def save_fit_model(model: GradientBoostingRegressor, path: Path | None = None) -> Path:
    """Save fit predictor model to disk."""
    path = Path(path) if path else config.FIT_MODEL_PKL
    joblib.dump(model, path)
    return path


def load_fit_model(path: Path | None = None) -> GradientBoostingRegressor:
    """Load fit predictor model from disk."""
    path = Path(path) if path else config.FIT_MODEL_PKL
    if not path.exists():
        raise FileNotFoundError(f"Fit predictor model not found at {path}.")
    return joblib.load(path)
