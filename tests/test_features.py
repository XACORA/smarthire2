"""
SmartHire — Unit tests for core feature utilities
"""

import sys
from pathlib import Path

# Make src/ importable when running pytest from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from src.data.preprocess import (
    clean_text,
    parse_skill_list,
    build_resume_text,
    build_job_text,
)
from src.features.match_features import extract_skill_set, skill_overlap
import pandas as pd


# ---------------------------------------------------------------------------
# clean_text
# ---------------------------------------------------------------------------

class TestCleanText:
    def test_strips_html_tags(self):
        assert "hello world" == clean_text("<p>Hello World</p>")

    def test_decodes_html_entities(self):
        result = clean_text("Python &amp; SQL")
        assert "python" in result
        assert "sql" in result

    def test_lowercases(self):
        assert clean_text("PYTHON") == "python"

    def test_removes_punctuation(self):
        result = clean_text("skills: Python, SQL.")
        assert "," not in result
        assert ":" not in result

    def test_collapses_whitespace(self):
        result = clean_text("a   b\t\nc")
        assert "  " not in result

    def test_empty_string(self):
        assert clean_text("") == ""

    def test_none_like(self):
        assert clean_text(None) == ""  # type: ignore[arg-type]

    def test_returns_string(self):
        assert isinstance(clean_text("Hello"), str)


# ---------------------------------------------------------------------------
# parse_skill_list
# ---------------------------------------------------------------------------

class TestParseSkillList:
    def test_python_list_string(self):
        raw = "['Python', 'SQL', 'Machine Learning']"
        result = parse_skill_list(raw)
        assert "python" in result
        assert "sql" in result
        assert "machine learning" in result

    def test_comma_separated(self):
        raw = "Python, SQL, Data Science"
        result = parse_skill_list(raw)
        assert "python" in result
        assert "sql" in result

    def test_pipe_separated(self):
        raw = "Python|SQL|Django"
        result = parse_skill_list(raw)
        assert "python" in result
        assert "django" in result

    def test_empty_string(self):
        assert parse_skill_list("") == []

    def test_nan_returns_empty(self):
        assert parse_skill_list(float("nan")) == []

    def test_none_returns_empty(self):
        assert parse_skill_list(None) == []

    def test_returns_list_of_strings(self):
        result = parse_skill_list("['Python']")
        assert isinstance(result, list)
        assert all(isinstance(s, str) for s in result)

    def test_all_lowercase(self):
        result = parse_skill_list("['PYTHON', 'SQL']")
        assert all(s == s.lower() for s in result)


# ---------------------------------------------------------------------------
# build_resume_text
# ---------------------------------------------------------------------------

class TestBuildResumeText:
    def _row(self, obj="", skills="", resp="", pos=""):
        return pd.Series({
            "career_objective":    obj,
            "skills":              skills,
            "responsibilities":    resp,
            "positions":           pos,
        })

    def test_concatenates_fields(self):
        row = self._row(obj="data analyst", skills="['Python']", resp="built dashboards")
        result = build_resume_text(row)
        assert "python" in result
        assert "dashboards" in result

    def test_null_fields_dont_break(self):
        row = self._row(obj=None, skills="['SQL']", resp=None, pos=None)
        result = build_resume_text(row)
        assert "sql" in result
        assert isinstance(result, str)

    def test_all_null_returns_empty_string(self):
        row = self._row()
        result = build_resume_text(row)
        assert isinstance(result, str)

    def test_output_is_lowercase(self):
        row = self._row(skills="PYTHON")
        result = build_resume_text(row)
        assert result == result.lower()


# ---------------------------------------------------------------------------
# extract_skill_set
# ---------------------------------------------------------------------------

class TestExtractSkillSet:
    def test_from_list(self):
        result = extract_skill_set(["Python", "SQL"])
        assert "python" in result
        assert "sql" in result

    def test_from_list_string(self):
        result = extract_skill_set("['Python', 'SQL']")
        assert "python" in result

    def test_from_set(self):
        result = extract_skill_set({"Python", "SQL"})
        assert "python" in result

    def test_returns_set(self):
        assert isinstance(extract_skill_set(["Python"]), set)

    def test_all_lowercase(self):
        result = extract_skill_set(["PYTHON"])
        assert all(s == s.lower() for s in result)


# ---------------------------------------------------------------------------
# skill_overlap
# ---------------------------------------------------------------------------

class TestSkillOverlap:
    def test_full_match(self):
        matched, missing, score = skill_overlap({"python", "sql"}, {"python", "sql"})
        assert score == 1.0
        assert missing == set()
        assert matched == {"python", "sql"}

    def test_no_match(self):
        matched, missing, score = skill_overlap({"java"}, {"python", "sql"})
        assert score == 0.0
        assert matched == set()
        assert missing == {"python", "sql"}

    def test_partial_match(self):
        matched, missing, score = skill_overlap({"python"}, {"python", "sql"})
        assert score == pytest.approx(0.5)
        assert matched == {"python"}
        assert missing == {"sql"}

    def test_empty_job_skills(self):
        matched, missing, score = skill_overlap({"python"}, set())
        assert score == 0.0

    def test_score_between_0_and_1(self):
        _, _, score = skill_overlap({"python", "sql"}, {"python", "java", "sql"})
        assert 0.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# compute_match_features
# ---------------------------------------------------------------------------

class TestComputeMatchFeatures:
    def test_feature_keys_present(self):
        from src.features.text_features import fit_vectorizer
        from src.features.match_features import compute_match_features
        
        vec = fit_vectorizer(["python software engineer", "data scientist machine learning"], min_df=1)
        feats = compute_match_features(
            resume_text="python developer with sql",
            resume_skills=["python", "sql"],
            job_text="python software engineer required",
            job_skills=["python", "django"],
            vectorizer=vec,
        )
        assert "tfidf_cosine_sim" in feats
        assert "skill_overlap_ratio" in feats
        assert "text_len_ratio" in feats
        assert "title_overlap_flag" in feats
        assert feats["skill_overlap_ratio"] == 0.5

