"""
SmartHire — Skill Matching & Feature Extraction
Normalizes skills, computes overlap scores, and extracts match features.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from src.data.preprocess import parse_skill_list, clean_text

COMMON_STOP_WORDS = set(ENGLISH_STOP_WORDS) | {
    "for", "and", "or", "in", "to", "on", "is", "as", "at", "by", "with", "from",
    "the", "a", "an", "of", "be", "this", "that", "it", "we", "you", "he", "she",
    "they", "my", "your", "our", "their", "are", "was", "were", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall", "should",
    "can", "could", "may", "might", "must", "not", "no", "but", "so", "if", "or",
    "because", "until", "while", "about", "against", "between", "into", "through",
    "during", "before", "after", "above", "below", "to", "from", "up", "down", "in",
    "out", "off", "over", "under", "again", "further", "then", "once", "here", "there",
    "when", "where", "why", "how", "all", "any", "both", "each", "few", "more", "most",
    "other", "some", "such", "no", "nor", "only", "own", "same", "so", "than", "too",
    "very", "s", "t", "can", "will", "just", "don", "should", "now", "d", "ll", "m",
    "o", "re", "ve", "y", "ain", "aren", "couldn", "didn", "doesn", "hadn", "hasn",
    "haven", "isn", "ma", "mightn", "mustn", "needn", "shan", "shouldn", "wasn",
    "weren", "won", "wouldn", "de", "en", "em", "la", "el", "le", "un", "non"
}

VALID_SHORT_TECH_TERMS = {
    "c", "r", "ai", "ml", "db", "qa", "ui", "ux", "it", "js", "ts", "go",
    "py", "aws", "gcp", "api", "bi", "ar", "vr", "os", "ip", "ci", "cd"
}


def extract_skill_set(raw) -> set[str]:
    """Extract a normalized set of skill tokens from a resume field or list."""
    if isinstance(raw, (list, set)):
        raw_tokens = [str(s).strip().lower() for s in raw if str(s).strip()]
    else:
        tokens = parse_skill_list(raw)
        if tokens:
            raw_tokens = tokens
        else:
            cleaned = clean_text(str(raw))
            raw_tokens = cleaned.split()

    filtered = set()
    for t in raw_tokens:
        t_clean = t.strip().lower()
        if not t_clean or t_clean in COMMON_STOP_WORDS:
            continue
        if len(t_clean) < 3 and t_clean not in VALID_SHORT_TECH_TERMS:
            continue
        filtered.add(t_clean)

    return filtered


def skill_overlap(resume_skills: set[str], job_skills: set[str]) -> tuple[set[str], set[str], float]:
    """Compute matched skills, missing skills, and Jaccard coverage score."""
    if not job_skills:
        return resume_skills.copy(), set(), 0.0

    matched = resume_skills & job_skills
    missing = job_skills - resume_skills
    score = len(matched) / len(job_skills)
    return matched, missing, score


def get_role_vocabulary(
    role_name: str,
    job_df,
    vectorizer: TfidfVectorizer,
    job_text_col: str,
    title_col: str,
    query_col: str,
    top_n: int = 30,
) -> list[tuple[str, float]]:
    """Extract top-N TF-IDF terms for a target role from the job corpus."""
    role_lower = role_name.strip().lower()

    mask_exact = (
        job_df[title_col].str.lower().str.strip() == role_lower
    ) | (
        job_df[query_col].str.lower().str.strip() == role_lower
    )

    if mask_exact.sum() == 0:
        mask_exact = (
            job_df[title_col].str.lower().str.contains(role_lower, regex=False, na=False)
        ) | (
            job_df[query_col].str.lower().str.contains(role_lower, regex=False, na=False)
        )

    subset = job_df.loc[mask_exact, job_text_col]
    if len(subset) == 0:
        return []

    role_matrix = vectorizer.transform(subset)
    mean_weights = np.asarray(role_matrix.mean(axis=0)).flatten()

    feature_names = np.array(vectorizer.get_feature_names_out())
    top_idx = np.argsort(mean_weights)[::-1][:top_n]

    return [(feature_names[i], float(mean_weights[i])) for i in top_idx]


def compute_match_features(
    resume_text: str,
    resume_skills: set[str] | list[str],
    job_text: str,
    job_skills: set[str] | list[str],
    vectorizer: TfidfVectorizer,
) -> dict[str, float]:
    """Extract engineered numerical match features for candidate fit prediction."""
    from sklearn.metrics.pairwise import cosine_similarity

    res_set = extract_skill_set(resume_skills) if not isinstance(resume_skills, set) else resume_skills
    job_set = extract_skill_set(job_skills) if not isinstance(job_skills, set) else job_skills

    if resume_text and job_text:
        r_vec = vectorizer.transform([resume_text])
        j_vec = vectorizer.transform([job_text])
        cosine_sim = float(cosine_similarity(r_vec, j_vec)[0, 0])
    else:
        cosine_sim = 0.0

    _, _, overlap_score = skill_overlap(res_set, job_set)

    r_len = len(resume_text.split())
    j_len = max(1, len(job_text.split()))
    len_ratio = min(float(r_len) / float(j_len), 3.0)

    title_overlap = 0.0
    res_words = set(resume_text.lower().split())
    job_words = set(job_text.lower().split()[:15])
    if res_words & job_words:
        title_overlap = 1.0

    return {
        "tfidf_cosine_sim":    round(cosine_sim, 4),
        "skill_overlap_ratio": round(overlap_score, 4),
        "skill_count_resume":  float(len(res_set)),
        "skill_count_job":     float(len(job_set)),
        "text_len_ratio":      round(len_ratio, 4),
        "title_overlap_flag":  title_overlap,
    }
