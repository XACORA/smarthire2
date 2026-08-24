"""
SmartHire — Resume Parser
Extracts structured text, skills, and sections from resume input files or strings.
"""

from src.data.preprocess import clean_text, parse_skill_list
from src.features.match_features import extract_skill_set


def parse_resume(raw_text: str) -> dict:
    """
    Parse a raw resume string into structured fields.

    Parameters
    ----------
    raw_text : str

    Returns
    -------
    dict
        {
            "clean_text": str,
            "skills": list[str],
            "word_count": int
        }
    """
    cleaned = clean_text(raw_text)
    skills = sorted(list(extract_skill_set(raw_text)))

    return {
        "clean_text": cleaned,
        "skills": skills,
        "word_count": len(cleaned.split()),
    }
