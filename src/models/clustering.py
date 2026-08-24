"""
SmartHire — Job Market Clustering
K-Means clustering and topic analysis on sparse TF-IDF job matrices.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from src import config


def fit_kmeans_clusters(
    job_matrix: sp.csr_matrix,
    n_clusters: int = config.N_MARKET_CLUSTERS,
    random_state: int = 42,
) -> KMeans:
    """Fit K-Means clustering model on TF-IDF sparse matrix."""
    kmeans = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        max_iter=300,
        n_init=10,
        random_state=random_state,
    )
    kmeans.fit(job_matrix)
    return kmeans


def extract_cluster_topics(
    kmeans_model: KMeans,
    vectorizer: TfidfVectorizer,
    top_n: int = 10,
) -> dict[int, list[tuple[str, float]]]:
    """Extract top TF-IDF topic terms for each cluster."""
    feature_names = np.array(vectorizer.get_feature_names_out())
    cluster_centers = kmeans_model.cluster_centers_

    topics = {}
    for cluster_id, center in enumerate(cluster_centers):
        top_indices = np.argsort(center)[::-1][:top_n]
        top_words = [(feature_names[i], float(center[i])) for i in top_indices]
        topics[cluster_id] = top_words

    return topics


def assign_clusters(
    job_df: pd.DataFrame,
    job_matrix: sp.csr_matrix,
    kmeans_model: KMeans,
) -> pd.DataFrame:
    """Assign cluster labels and descriptive names to job DataFrame."""
    job_df = job_df.copy()
    cluster_labels = kmeans_model.predict(job_matrix)
    job_df["cluster_id"] = cluster_labels
    job_df["cluster_name"] = job_df["cluster_id"].apply(lambda cid: f"Cluster #{cid + 1}")
    return job_df


def save_clustering_artifacts(
    kmeans_model: KMeans,
    job_clusters_df: pd.DataFrame,
    model_path: Path | None = None,
    csv_path: Path | None = None,
):
    """Save KMeans model and clustered job DataFrame."""
    m_path = Path(model_path) if model_path else config.KMEANS_MODEL_PKL
    c_path = Path(csv_path) if csv_path else config.JOB_CLUSTERS_CSV

    joblib.dump(kmeans_model, m_path)
    job_clusters_df.to_csv(c_path, index=False)


def load_clustering_artifacts(
    model_path: Path | None = None,
    csv_path: Path | None = None,
) -> tuple[KMeans, pd.DataFrame]:
    """Load KMeans model and clustered job DataFrame."""
    m_path = Path(model_path) if model_path else config.KMEANS_MODEL_PKL
    c_path = Path(csv_path) if csv_path else config.JOB_CLUSTERS_CSV

    if not m_path.exists() or not c_path.exists():
        raise FileNotFoundError(f"Clustering artifacts not found at {m_path} or {c_path}.")

    kmeans = joblib.load(m_path)
    df_clusters = pd.read_csv(c_path)
    return kmeans, df_clusters
