"""
Component A: Content-Based Movie Recommendation Engine.
Uses TF-IDF Vectorization (unigrams + bigrams) and Cosine Similarity
over preprocessed movie metadata (genres, keywords, director, cast, overview).
"""

import difflib
from typing import List, Tuple, Optional
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import (
    TFIDF_MAX_FEATURES,
    TFIDF_NGRAM_RANGE,
    TFIDF_ARTIFACTS_PATH,
    ensure_directories
)


class ContentBasedRecommender:
    """TF-IDF + Cosine Similarity Content-Based Recommender."""

    def __init__(
        self,
        max_features: int = TFIDF_MAX_FEATURES,
        ngram_range: Tuple[int, int] = TFIDF_NGRAM_RANGE
    ):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            stop_words="english",
            ngram_range=self.ngram_range,
            sublinear_tf=True
        )
        self.movies_df: Optional[pd.DataFrame] = None
        self.tfidf_matrix = None
        self.cosine_sim_matrix: Optional[np.ndarray] = None
        self._title_to_idx: dict = {}

    def fit(self, movies_df: pd.DataFrame, save_artifacts: bool = True) -> "ContentBasedRecommender":
        """Fit TF-IDF vectorizer on `metadata_soup` and compute pairwise cosine similarity."""
        if "metadata_soup" not in movies_df.columns:
            raise ValueError("movies_df must contain a 'metadata_soup' column. Run data preprocessing first.")

        self.movies_df = movies_df.reset_index(drop=True).copy()
        self.tfidf_matrix = self.vectorizer.fit_transform(self.movies_df["metadata_soup"].fillna(""))
        self.cosine_sim_matrix = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)

        self._title_to_idx = {
            title.lower().strip(): idx
            for idx, title in enumerate(self.movies_df["title"])
        }

        if save_artifacts:
            self.save()

        return self

    def save(self, path=TFIDF_ARTIFACTS_PATH) -> None:
        """Persist fitted TF-IDF artifacts to disk so inference starts instantly."""
        ensure_directories()
        joblib.dump(
            {
                "vectorizer": self.vectorizer,
                "tfidf_matrix": self.tfidf_matrix,
                "cosine_sim_matrix": self.cosine_sim_matrix,
                "movies_df": self.movies_df,
            },
            path
        )

    def load(self, path=TFIDF_ARTIFACTS_PATH) -> bool:
        """Load precomputed TF-IDF artifacts if available."""
        if not path.exists():
            return False
        data = joblib.load(path)
        self.vectorizer = data["vectorizer"]
        self.tfidf_matrix = data["tfidf_matrix"]
        self.cosine_sim_matrix = data["cosine_sim_matrix"]
        self.movies_df = data["movies_df"]
        self._title_to_idx = {
            title.lower().strip(): idx
            for idx, title in enumerate(self.movies_df["title"])
        }
        return True

    def resolve_title(self, query_title: str) -> Tuple[Optional[str], Optional[int], List[str]]:
        """
        Match user-supplied movie title (case-insensitive exact match first,
        then closest fuzzy matches if misspelled).
        """
        if self.movies_df is None:
            raise RuntimeError("Recommender must be fitted or loaded before querying.")

        cleaned = query_title.lower().strip()
        if cleaned in self._title_to_idx:
            idx = self._title_to_idx[cleaned]
            return self.movies_df.loc[idx, "title"], idx, []

        all_titles = self.movies_df["title"].tolist()
        close = difflib.get_close_matches(query_title, all_titles, n=3, cutoff=0.55)
        if close:
            matched_title = close[0]
            idx = self._title_to_idx[matched_title.lower().strip()]
            return matched_title, idx, close

        return None, None, []

    def recommend(self, movie_title: str, top_k: int = 10) -> Tuple[str, pd.DataFrame]:
        """
        Return the resolved seed movie title and a DataFrame of the top-K most similar movies
        ranked purely by Cosine Similarity.
        """
        matched_title, idx, _ = self.resolve_title(movie_title)
        if matched_title is None or idx is None:
            raise ValueError(f"Movie '{movie_title}' was not found in the dataset.")

        sim_scores = list(enumerate(self.cosine_sim_matrix[idx]))
        # Exclude the query movie itself (index == idx)
        sim_scores = [pair for pair in sim_scores if pair[0] != idx]
        sim_scores.sort(key=lambda x: x[1], reverse=True)

        top_candidates = sim_scores[:top_k]
        candidate_indices = [i for i, _ in top_candidates]
        raw_similarities = np.array([float(s) for _, s in top_candidates], dtype=float)

        # Min-max normalization within candidate pool (preserves relative spread in [0, 1])
        if len(raw_similarities) > 1 and raw_similarities.max() > raw_similarities.min():
            norm_similarities = (raw_similarities - raw_similarities.min()) / (
                raw_similarities.max() - raw_similarities.min()
            )
        else:
            norm_similarities = raw_similarities.copy()

        results = self.movies_df.iloc[candidate_indices].copy().reset_index(drop=True)
        results["raw_cosine_similarity"] = np.round(raw_similarities, 4)
        results["normalized_content_score"] = np.round(norm_similarities, 4)
        results["content_rank"] = range(1, len(results) + 1)
        return matched_title, results
