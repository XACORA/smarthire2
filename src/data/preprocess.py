"""
SmartHire — Text Preprocessing
Normalizes text fields and assembles feature strings for TF-IDF.
"""

import ast
import html
import re
import pandas as pd
from src import config

_HTML_TAG_RE   = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_RE      = re.compile(r"[^\w\s]")


def clean_text(text: str) -> str:
    """Normalize raw text: unescape HTML, remove tags/punct, lowercase."""
    if not isinstance(text, str) or not text.strip():
        return ""
    text = html.unescape(text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = text.lower()
    text = _PUNCT_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def parse_skill_list(raw) -> list[str]:
    """Parse skills column from list-string or delimiter-separated string."""
    if pd.isna(raw) or str(raw).strip() == "":
        return []

    raw_str = str(raw).strip()

    if raw_str.startswith("["):
        try:
            parsed = ast.literal_eval(raw_str)
            if isinstance(parsed, list):
                return [str(s).strip().lower() for s in parsed if str(s).strip()]
        except (ValueError, SyntaxError):
            pass

    tokens = re.split(r"[,|;/]", raw_str)
    return [t.strip().lower() for t in tokens if t.strip()]


def _safe(val) -> str:
    if pd.isna(val):
        return ""
    s = str(val).strip()
    return s.strip("[]").replace("'", "").replace('"', "")


def build_resume_text(row: pd.Series) -> str:
    """Concatenate career objective, skills, responsibilities, and positions."""
    parts = [
        _safe(row.get(config.RESUME_OBJ_COL, "")),
        _safe(row.get(config.RESUME_SKILLS_COL, "")),
        _safe(row.get(config.RESUME_RESP_COL, "")),
        _safe(row.get(config.RESUME_POS_COL, "")),
    ]
    return clean_text(" ".join(p for p in parts if p))


def build_job_text(row: pd.Series) -> str:
    """Concatenate title, query, and description text."""
    title = _safe(row.get(config.JOB_TITLE_COL, ""))
    query = _safe(row.get(config.JOB_QUERY_COL, ""))
    desc  = _safe(row.get(config.JOB_DESC_COL, ""))

    return clean_text(f"{title} {title} {query} {query} {desc}")


def prepare_resumes(df: pd.DataFrame) -> pd.DataFrame:
    """Clean resume DataFrame and assemble text/skills fields."""
    df = df.copy().dropna(subset=[config.RESUME_LABEL_COL])
    df[config.RESUME_LABEL_COL] = df[config.RESUME_LABEL_COL].astype(str).str.strip()

    counts = df[config.RESUME_LABEL_COL].value_counts()
    rare = counts[counts < config.MIN_SAMPLES_PER_CLASS].index
    if len(rare):
        df = df[~df[config.RESUME_LABEL_COL].isin(rare)]

    df[config.RESUME_TEXT_COL] = df.apply(build_resume_text, axis=1)
    df["skills_list"] = df[config.RESUME_SKILLS_COL].apply(parse_skill_list)
    df = df[df[config.RESUME_TEXT_COL].str.strip() != ""].reset_index(drop=True)
    return df


def prepare_jobs(df: pd.DataFrame) -> pd.DataFrame:
    """Clean job DataFrame and assemble job text field."""
    df = df.copy()
    for col in [config.JOB_TITLE_COL, config.JOB_QUERY_COL, config.JOB_DESC_COL]:
        if col in df.columns:
            df[col] = df[col].fillna("")

    df[config.JOB_TEXT_COL] = df.apply(build_job_text, axis=1)
    df = df[df[config.JOB_TEXT_COL].str.strip() != ""].reset_index(drop=True)
    return df
