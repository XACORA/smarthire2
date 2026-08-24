from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

from src import config
from src.features.text_features import (
    fit_vectorizer,
    save_vectorizer,
    load_vectorizer,
    transform_texts,
)


# ---------------------------------------------------------------------------
# Build and persist job matrix
# ---------------------------------------------------------------------------

def build_job_matrix(
    job_texts: list[str] | pd.Series,
    vectorizer: TfidfVectorizer,
) -> sp.csr_matrix:
    """
    Transform all job texts into TF-IDF vectors using a pre-fitted vectorizer.

    Parameters
    ----------
    job_texts  : iterable of str   Cleaned job text strings.
    vectorizer : TfidfVectorizer   Must already be fitted on the same corpus.

    Returns
    -------
    scipy.sparse.csr_matrix
        Shape (n_jobs, vocabulary_size).
    """
    matrix = vectorizer.transform(list(job_texts))
    print(f"[build_job_matrix] Job matrix shape: {matrix.shape}")
    return matrix


def save_job_matrix(matrix: sp.csr_matrix, path: Path | None = None) -> Path:
    """Persist the sparse job matrix to disk."""
    path = Path(path) if path else config.JOB_MATRIX_NPZ
    sp.save_npz(str(path), matrix)
    print(f"[save_job_matrix] Job matrix saved to {path}")
    return path


def load_job_matrix(path: Path | None = None) -> sp.csr_matrix:
    """Load the sparse job matrix from disk."""
    path = Path(path) if path else config.JOB_MATRIX_NPZ
    if not path.exists():
        raise FileNotFoundError(
            f"Job matrix not found at {path}. "
            "Run notebook 03_recommender.ipynb first."
        )
    return sp.load_npz(str(path))


# ---------------------------------------------------------------------------
# Recommendation
# ---------------------------------------------------------------------------

def recommend_jobs(
    resume_text: str,
    vectorizer: TfidfVectorizer,
    job_matrix: sp.csr_matrix,
    job_df: pd.DataFrame,
    top_n: int | None = None,
    filters: dict | None = None,
) -> pd.DataFrame:
    """
    Recommend the top-N most similar jobs for a given resume text.

    Parameters
    ----------
    resume_text : str
        Cleaned resume text (output of build_resume_text / clean_text).
    vectorizer  : TfidfVectorizer
        Fitted job-corpus vectorizer loaded via load_vectorizer().
    job_matrix  : csr_matrix
        Pre-built job matrix loaded via load_job_matrix().
    job_df      : pd.DataFrame
        Clean job DataFrame (one row per job, same order as job_matrix).
    top_n       : int, optional
        Number of recommendations to return.  Defaults to config.TOP_N_RECOMMENDATIONS.
    filters     : dict, optional
        Optional column-value filters applied before scoring.
        E.g. {"worktype": "Remote", "seniority": "Entry level"}

    Returns
    -------
    pd.DataFrame
        Top-N job rows with an added `similarity_score` column (0–1),
        sorted descending by similarity.
    """
    top_n  = top_n or config.TOP_N_RECOMMENDATIONS
    job_df = job_df.copy()

    # Apply optional pre-filters
    mask = pd.Series([True] * len(job_df), index=job_df.index)
    if filters:
        for col, val in filters.items():
            if col in job_df.columns and val:
                mask &= job_df[col].str.lower().str.strip() == str(val).lower().strip()

    filtered_df     = job_df[mask].copy()
    filtered_matrix = job_matrix[mask.values]

    if len(filtered_df) == 0:
        return pd.DataFrame()

    # Transform resume into job-corpus space
    resume_vec = vectorizer.transform([resume_text])   # (1, vocab)

    # Cosine similarity between resume and every job
    scores = cosine_similarity(resume_vec, filtered_matrix).flatten()

    # Attach scores and return top-N
    filtered_df["similarity_score"] = scores
    result = (
        filtered_df
        .sort_values("similarity_score", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return result


# ---------------------------------------------------------------------------
# Full pipeline (for notebooks): fit → build → save
# ---------------------------------------------------------------------------

def build_and_save_recommender(
    job_texts: list[str] | pd.Series,
    vectorizer_path: Path | None = None,
    matrix_path: Path | None = None,
    **vectorizer_kwargs,
) -> tuple[TfidfVectorizer, sp.csr_matrix]:
    """
    Convenience: fit vectorizer on job corpus, build matrix, persist both.

    Returns
    -------
    (vectorizer, job_matrix)
    """
    vec    = fit_vectorizer(list(job_texts), **vectorizer_kwargs)
    matrix = build_job_matrix(job_texts, vec)
    save_vectorizer(vec,    vectorizer_path)
    save_job_matrix(matrix, matrix_path)
    return vec, matrix
