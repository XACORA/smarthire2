"""
SmartHire — TF-IDF Vectorizer Utilities
Fits and manages the job-corpus TF-IDF vectorizer.
"""

from pathlib import Path
import joblib
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from src import config


def fit_vectorizer(corpus: list[str], **kwargs) -> TfidfVectorizer:
    """Fit a TF-IDF vectorizer on the job corpus."""
    params = dict(
        max_features  = config.TFIDF_MAX_FEATURES,
        ngram_range   = config.TFIDF_NGRAM_RANGE,
        min_df        = config.TFIDF_MIN_DF,
        max_df        = config.TFIDF_MAX_DF,
        sublinear_tf  = True,
        strip_accents = "unicode",
        stop_words    = "english",
    )
    params.update(kwargs)

    vec = TfidfVectorizer(**params)
    vec.fit(corpus)
    return vec


def save_vectorizer(vectorizer: TfidfVectorizer, path: Path | None = None) -> Path:
    """Save fitted vectorizer to disk."""
    path = Path(path) if path else config.VECTORIZER_PKL
    joblib.dump(vectorizer, path)
    return path


def load_vectorizer(path: Path | None = None) -> TfidfVectorizer:
    """Load fitted vectorizer from disk."""
    path = Path(path) if path else config.VECTORIZER_PKL
    if not path.exists():
        raise FileNotFoundError(f"Vectorizer not found at {path}.")
    return joblib.load(path)


def transform_texts(texts: list[str], vectorizer: TfidfVectorizer) -> sp.csr_matrix:
    """Transform texts using pre-fitted vectorizer."""
    return vectorizer.transform(texts)


def get_feature_names(vectorizer: TfidfVectorizer) -> np.ndarray:
    """Return vocabulary terms array."""
    return np.array(vectorizer.get_feature_names_out())
