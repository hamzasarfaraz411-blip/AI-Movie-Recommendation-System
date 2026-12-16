"""
Dataset Download & Preparation Utility.
- Downloads/verifies the Stanford IMDb Large Movie Review Dataset via Hugging Face `datasets`.
- Automatically converts full Kaggle TMDB 5000 CSVs (if placed in `data/raw/`) into `data/movies.csv`.
- Validates existing `data/movies.csv` and `data/reviews.csv` so the project always runs cleanly.
"""

import ast
from pathlib import Path
import pandas as pd

from src.config import (
    DATA_DIR, RAW_DATA_DIR, MOVIES_CSV, REVIEWS_CSV,
    IMDB_DATASET_NAME, ensure_directories
)
from src.data_preprocessing import load_and_preprocess_all


def download_imdb_dataset(save_sample_csv: bool = True) -> dict:
    """
    Download the official Stanford IMDb dataset (`stanfordnlp/imdb`, Maas et al., 2011)
    via Hugging Face `datasets` and cache it locally for DistilBERT fine-tuning.
    """
    ensure_directories()
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("Please install `datasets` via: pip install datasets") from exc

    print(f"[Dataset] Loading '{IMDB_DATASET_NAME}' from Hugging Face Hub...")
    dataset = load_dataset(IMDB_DATASET_NAME)
    train_len = len(dataset["train"])
    test_len = len(dataset["test"])
    print(f"[Dataset] IMDb loaded successfully -> Train: {train_len:,} reviews | Test: {test_len:,} reviews")

    if save_sample_csv:
        imdb_preview_path = DATA_DIR / "processed" / "imdb_preview_sample.csv"
        sample_df = pd.DataFrame(dataset["train"].select(range(min(200, train_len))))
        sample_df.to_csv(imdb_preview_path, index=False)
        print(f"[Dataset] Saved 200-row inspection preview to: {imdb_preview_path}")

    return {"train_count": train_len, "test_count": test_len}


def convert_tmdb_5000_if_available() -> bool:
    """
    If the user downloads Kaggle's TMDB 5000 Movie Dataset (`tmdb_5000_movies.csv`
    and optionally `tmdb_5000_credits.csv`) into `data/raw/`, merge and standardize
    it into `data/movies.csv`.
    """
    tmdb_movies_file = RAW_DATA_DIR / "tmdb_5000_movies.csv"
    tmdb_credits_file = RAW_DATA_DIR / "tmdb_5000_credits.csv"

    if not tmdb_movies_file.exists():
        return False

    print(f"[Dataset] Found full TMDB 5000 dataset at {tmdb_movies_file}. Converting...")
    movies = pd.read_csv(tmdb_movies_file)

    if tmdb_credits_file.exists():
        credits = pd.read_csv(tmdb_credits_file)
        if "movie_id" in credits.columns:
            credits = credits.rename(columns={"movie_id": "id"})
        movies = movies.merge(credits[["id", "cast", "crew"]], on="id", how="left")

        def extract_director(crew_str):
            if not isinstance(crew_str, str):
                return ""
            try:
                crew_list = ast.literal_eval(crew_str)
                for member in crew_list:
                    if member.get("job") == "Director":
                        return member.get("name", "")
            except (ValueError, SyntaxError):
                pass
            return ""

        movies["director"] = movies["crew"].apply(extract_director)
    else:
        movies["director"] = ""
        movies["cast"] = ""

    standardized = pd.DataFrame({
        "movie_id": movies["id"],
        "title": movies["title"],
        "genres": movies.get("genres", ""),
        "keywords": movies.get("keywords", ""),
        "director": movies["director"],
        "cast": movies["cast"],
        "overview": movies.get("overview", ""),
        "vote_average": movies.get("vote_average", 0.0),
        "vote_count": movies.get("vote_count", 0),
        "release_date": movies.get("release_date", "")
    })
    standardized.to_csv(MOVIES_CSV, index=False)
    print(f"[Dataset] Updated {MOVIES_CSV} with {len(standardized):,} TMDB movies.")
    return True


def prepare_all_datasets(download_imdb: bool = True) -> None:
    """Run full data preparation workflow."""
    ensure_directories()
    converted = convert_tmdb_5000_if_available()
    if not converted:
        print(f"[Dataset] Using active movie metadata file: {MOVIES_CSV}")

    movies_df, reviews_df = load_and_preprocess_all(save_processed=True)
    print(f"[Dataset] Cleaned Movies: {len(movies_df)} | Cleaned Reviews: {len(reviews_df)} (covering {reviews_df['movie_id'].nunique() if len(reviews_df) else 0} movies)")

    if download_imdb:
        download_imdb_dataset(save_sample_csv=True)
