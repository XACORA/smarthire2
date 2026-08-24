"""
SmartHire — Data Loader
Utilities to read raw datasets into pandas DataFrames.
"""

import pandas as pd
from src import config


def load_resumes() -> pd.DataFrame:
    """Load raw resume dataset with UTF-8 BOM handled."""
    df = pd.read_csv(
        config.RESUME_FILE,
        encoding="utf-8-sig",
        on_bad_lines="skip",
    )
    df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]
    return df


def load_jobs(usecols: list | None = None) -> pd.DataFrame:
    """Load raw job postings dataset and drop duplicate IDs."""
    cols = usecols if usecols is not None else config.JOBS_USECOLS

    df = pd.read_csv(
        config.JOBS_FILE,
        encoding="latin-1",
        usecols=cols,
        on_bad_lines="skip",
    )

    before = len(df)
    df = df.drop_duplicates(subset=[config.JOB_ID_COL])
    after = len(df)
    if before != after:
        print(f"[load_jobs] Dropped {before - after:,} duplicate rows ({after:,} remain).")

    return df
