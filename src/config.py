"""
SmartHire — Central Configuration
Path constants and column name mappings.
"""

from pathlib import Path

# Directory layout
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR   = PROJECT_ROOT / "data" / "raw"
INTERIM_DIR    = PROJECT_ROOT / "data" / "interim"
PROCESSED_DIR  = PROJECT_ROOT / "data" / "processed"
MODELS_DIR     = PROJECT_ROOT / "models"
REPORTS_DIR    = PROJECT_ROOT / "reports"
FIGURES_DIR    = REPORTS_DIR / "figures"

for _d in (INTERIM_DIR, PROCESSED_DIR, MODELS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Raw data filenames
RESUME_FILE = RAW_DATA_DIR / "resume_data.csv"
JOBS_FILE   = RAW_DATA_DIR / "June 2026.csv"

# Resume dataset column mappings
RESUME_LABEL_COL   = "job_position_name"
RESUME_TEXT_COL    = "resume_text"
RESUME_SKILLS_COL  = "skills"
RESUME_OBJ_COL     = "career_objective"
RESUME_RESP_COL    = "responsibilities"
RESUME_POS_COL     = "positions"
RESUME_SCORE_COL   = "matched_score"

# Job dataset column mappings
JOB_ID_COL      = "jobid"
JOB_TITLE_COL   = "title"
JOB_QUERY_COL   = "searchquery"
JOB_DESC_COL    = "descriptiontext"
JOB_LOC_COL     = "location"
JOB_SENIORITY   = "seniority"
JOB_WORKTYPE    = "worktype"
JOB_COMPANY     = "company"
JOB_URL_COL     = "joburl"
JOB_TEXT_COL    = "job_text"

JOBS_USECOLS = [
    JOB_ID_COL, JOB_TITLE_COL, JOB_QUERY_COL,
    JOB_DESC_COL, JOB_LOC_COL, JOB_SENIORITY,
    JOB_WORKTYPE, JOB_COMPANY, JOB_URL_COL,
]

# Model artifacts
CLASSIFIER_PKL       = MODELS_DIR / "resume_classifier.pkl"
VECTORIZER_PKL       = MODELS_DIR / "job_tfidf_vectorizer.pkl"
JOB_MATRIX_NPZ       = MODELS_DIR / "job_matrix.npz"
JOBS_CLEAN_CSV       = PROCESSED_DIR / "jobs_clean.csv"
FIT_MODEL_PKL        = MODELS_DIR / "fit_predictor.pkl"
KMEANS_MODEL_PKL     = MODELS_DIR / "kmeans_model.pkl"
JOB_CLUSTERS_CSV     = PROCESSED_DIR / "job_clusters.csv"
N_MARKET_CLUSTERS    = 8

# Preprocessing / training hyperparameters
MIN_SAMPLES_PER_CLASS = 10
TFIDF_MAX_FEATURES    = 20_000
TFIDF_NGRAM_RANGE     = (1, 2)
TFIDF_MIN_DF          = 3
TFIDF_MAX_DF          = 0.90
TOP_N_RECOMMENDATIONS = 10
TOP_N_ROLE_VOCAB      = 30
