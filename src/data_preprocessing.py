"""
Data Preprocessing Module for Movie Metadata and Audience Reviews.
Handles missing values, duplicates, JSON metadata parsing, text cleaning,
weighted metadata soup creation, and DistilBERT tokenization.
"""

import ast
from pathlib import Path
import re
from typing import Tuple, Optional
import pandas as pd

from src.config import (
    MOVIES_CSV, REVIEWS_CSV,
    PROCESSED_MOVIES_CSV, PROCESSED_REVIEWS_CSV,
    ensure_directories
)


def clean_review_text(text: str) -> str:
    """
    Clean raw IMDb or user movie review text while preserving semantic cues for DistilBERT.
    - Removes HTML line breaks (<br />, <br>)
    - Removes URLs
    - Collapses repeated whitespace
    """
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_metadata_text(text: str) -> str:
    """
    Normalize movie metadata text for TF-IDF vectorization:
    - Lowercases text
    - Removes punctuation/special characters
    - Collapses extra spaces
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _parse_json_names(value: str, limit: int = 5) -> str:
    """
    Helper to parse TMDB-style JSON lists (e.g., "[{'id': 28, 'name': 'Action'}]")
    into space-separated names. If already plain text, returns it directly.
    """
    if not isinstance(value, str) or not value.strip():
        return ""
    stripped = value.strip()
    if stripped.startswith("[") and stripped.endswith("]"):
        try:
            items = ast.literal_eval(stripped)
            names = [
                str(item.get("name", "")).replace(" ", "")
                for item in items[:limit]
                if isinstance(item, dict) and "name" in item
            ]
            return " ".join(names)
        except (ValueError, SyntaxError):
            return stripped
    return stripped


def prepare_movies_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean movie metadata DataFrame:
    1. Standardize ID column (`movie_id`).
    2. Drop rows missing `title` and deduplicate by `title`.
    3. Fill missing textual fields with empty strings and numeric ratings safely.
    4. Construct a weighted `metadata_soup` combining genres (2x), keywords (2x),
       director, cast, and plot overview for TF-IDF feature extraction.
    """
    df = df.copy()

    if "movie_id" not in df.columns and "id" in df.columns:
        df = df.rename(columns={"id": "movie_id"})
    if "movie_id" not in df.columns:
        df["movie_id"] = range(1, len(df) + 1)

    df = df.dropna(subset=["title"]).copy()
    df["title"] = df["title"].astype(str).str.strip()
    df = df[df["title"] != ""].drop_duplicates(subset=["title"], keep="first").reset_index(drop=True)

    for col in ["genres", "keywords", "director", "cast", "overview", "release_date"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)

    # Parse TMDB JSON columns if present
    df["genres_clean"] = df["genres"].apply(lambda x: _parse_json_names(x, limit=5))
    df["keywords_clean"] = df["keywords"].apply(lambda x: _parse_json_names(x, limit=8))
    df["cast_clean"] = df["cast"].apply(lambda x: _parse_json_names(x, limit=4))
    df["director_clean"] = df["director"].apply(lambda x: x.replace(" ", "") if "," not in x else x)

    for num_col in ["vote_average", "vote_count"]:
        if num_col not in df.columns:
            df[num_col] = 0.0
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce").fillna(0.0)

    # Weighted metadata soup: genres & keywords repeated twice to emphasize core thematic similarity
    raw_soup = (
        df["genres_clean"] + " " + df["genres_clean"] + " "
        + df["keywords_clean"] + " " + df["keywords_clean"] + " "
        + df["director_clean"] + " "
        + df["cast_clean"] + " "
        + df["overview"]
    )
    df["metadata_soup"] = raw_soup.apply(clean_metadata_text)
    return df


def prepare_reviews_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean movie reviews DataFrame:
    1. Drop rows with missing `review_text`.
    2. Apply `clean_review_text` to remove HTML artifacts and extra whitespace.
    3. Deduplicate identical reviews per movie.
    """
    df = df.copy()
    if "review_text" not in df.columns:
        raise ValueError("Reviews CSV must contain a 'review_text' column.")

    df = df.dropna(subset=["review_text"]).copy()
    df["review_text_clean"] = df["review_text"].astype(str).apply(clean_review_text)
    df = df[df["review_text_clean"].str.len() > 5].copy()

    dedup_cols = [c for c in ["movie_id", "movie_title", "review_text_clean"] if c in df.columns]
    df = df.drop_duplicates(subset=dedup_cols, keep="first").reset_index(drop=True)
    return df


def load_and_preprocess_all(
    movies_path: Optional[Path] = None,
    reviews_path: Optional[Path] = None,
    save_processed: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load movies and reviews CSV files, run preprocessing pipelines,
    optionally save cleaned datasets to `data/processed/`, and return both DataFrames.
    """
    ensure_directories()
    m_path = Path(movies_path) if movies_path else MOVIES_CSV
    r_path = Path(reviews_path) if reviews_path else REVIEWS_CSV

    if not m_path.exists():
        raise FileNotFoundError(f"Movies dataset not found at: {m_path}")

    raw_movies = pd.read_csv(m_path)
    clean_movies = prepare_movies_dataframe(raw_movies)

    if r_path.exists():
        raw_reviews = pd.read_csv(r_path)
        clean_reviews = prepare_reviews_dataframe(raw_reviews)
    else:
        clean_reviews = pd.DataFrame(columns=["review_id", "movie_id", "movie_title", "review_text_clean", "sentiment_label"])

    if save_processed:
        clean_movies.to_csv(PROCESSED_MOVIES_CSV, index=False)
        clean_reviews.to_csv(PROCESSED_REVIEWS_CSV, index=False)

    return clean_movies, clean_reviews
