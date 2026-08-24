"""
SmartHire — Skill Gap Report Engine
Computes skill coverage and missing skill rankings for a candidate vs target role.
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from src import config
from src.features.match_features import extract_skill_set, get_role_vocabulary, COMMON_STOP_WORDS, VALID_SHORT_TECH_TERMS


def compute_skill_gap(
    resume_skills: set[str],
    role_vocab: list[tuple[str, float]],
) -> dict:
    """Compare candidate skills to target role vocabulary."""
    present = []
    missing = []

    clean_vocab = []
    for term, weight in role_vocab:
        term_clean = term.strip().lower()
        if term_clean in COMMON_STOP_WORDS:
            continue
        if len(term_clean) < 3 and term_clean not in VALID_SHORT_TECH_TERMS:
            continue
        clean_vocab.append((term_clean, weight))

    for term, weight in clean_vocab:
        matched = False
        if term in resume_skills:
            matched = True
        else:
            if len(term) >= 4:
                matched = any(
                    term in rs or (len(rs) >= 4 and rs in term)
                    for rs in resume_skills
                )

        if matched:
            present.append((term, weight))
        else:
            missing.append((term, weight))

    total = len(clean_vocab)
    coverage = len(present) / total if total else 0.0
    gap_score = 1.0 - coverage

    return {
        "present": present,
        "missing": missing,
        "coverage": round(coverage, 4),
        "gap_score": round(gap_score, 4),
    }


def build_skill_gap_report(
    resume_text_or_skills,
    target_role: str,
    job_df: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    top_n: int | None = None,
) -> dict:
    """Build complete skill gap report for candidate vs target role."""
    top_n = top_n or config.TOP_N_ROLE_VOCAB

    role_vocab = get_role_vocabulary(
        role_name    = target_role,
        job_df       = job_df,
        vectorizer   = vectorizer,
        job_text_col = config.JOB_TEXT_COL,
        title_col    = config.JOB_TITLE_COL,
        query_col    = config.JOB_QUERY_COL,
        top_n        = top_n,
    )

    if not role_vocab:
        return {"error": f"No jobs matching '{target_role}' found in corpus."}

    resume_skills = extract_skill_set(resume_text_or_skills)
    gap = compute_skill_gap(resume_skills, role_vocab)

    return {
        "target_role":        target_role,
        "role_vocab_size":    len(role_vocab),
        "resume_skill_count": len(resume_skills),
        **gap,
    }


def format_gap_report(report: dict) -> str:
    """Format report as human-readable string."""
    if "error" in report:
        return f"❌ Error: {report['error']}"

    lines = [
        f"🎯 Target Role:    {report['target_role']}",
        f"📄 Resume Skills:  {report['resume_skill_count']} detected",
        f"📚 Role Vocab:     {report['role_vocab_size']} key terms",
        f"✅ Coverage:       {report['coverage'] * 100:.1f}%",
        f"📉 Gap Score:      {report['gap_score'] * 100:.1f}% to close",
        "",
        "✅ Present Skills:",
    ]
    for term, w in report["present"][:15]:
        lines.append(f"   • {term}  [{w:.4f}]")

    lines.append("\n❌ Missing Skills:")
    for term, w in report["missing"][:15]:
        lines.append(f"   • {term}  [{w:.4f}]")

    return "\n".join(lines)
