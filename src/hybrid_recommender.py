"""
Hybrid Movie Recommendation Engine.
Combines Component A (TF-IDF + Cosine Similarity) with Component B (Fine-Tuned DistilBERT Sentiment).

Explainable Scoring Formula:
    If reviews exist for candidate movie m:
        Final Score(m) = (Alpha * Normalized_Content_Similarity(m)) + (Beta * Sentiment_Score(m))
    If NO reviews exist for candidate movie m (strictly avoids inventing fake sentiment scores):
        Final Score(m) = Normalized_Content_Similarity(m)
"""

from typing import Optional, Tuple
import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_ALPHA,
    DEFAULT_BETA,
    DEFAULT_CANDIDATE_POOL,
    DEFAULT_TOP_K
)
from src.content_recommender import ContentBasedRecommender
from src.sentiment_analysis import SentimentPredictor


class HybridMovieRecommender:
    """Combines Content-Based Filtering and DistilBERT Sentiment Analysis."""

    def __init__(
        self,
        content_recommender: ContentBasedRecommender,
        reviews_df: pd.DataFrame,
        sentiment_predictor: Optional[SentimentPredictor] = None,
        alpha: float = DEFAULT_ALPHA,
        beta: float = DEFAULT_BETA
    ):
        if not np.isclose(alpha + beta, 1.0, atol=1e-4):
            raise ValueError(f"Alpha ({alpha}) + Beta ({beta}) must equal 1.0.")
        self.content_recommender = content_recommender
        self.reviews_df = reviews_df.copy() if reviews_df is not None else pd.DataFrame()
        self.sentiment_predictor = sentiment_predictor
        self.alpha = float(alpha)
        self.beta = float(beta)
        self._movie_sentiment_cache: dict = {}

    def _get_movie_reviews(self, movie_id: int, movie_title: str) -> list:
        """Retrieve actual available reviews for a candidate movie by ID or exact title."""
        if self.reviews_df.empty:
            return []

        text_col = "review_text_clean" if "review_text_clean" in self.reviews_df.columns else "review_text"
        matched = pd.DataFrame()

        if "movie_id" in self.reviews_df.columns:
            matched = self.reviews_df[self.reviews_df["movie_id"] == movie_id]
        if matched.empty and "movie_title" in self.reviews_df.columns:
            matched = self.reviews_df[
                self.reviews_df["movie_title"].astype(str).str.lower().str.strip()
                == str(movie_title).lower().strip()
            ]

        if matched.empty:
            return []
        return matched[text_col].dropna().astype(str).tolist()

    def compute_movie_sentiment(self, movie_id: int, movie_title: str) -> Tuple[Optional[float], int, str]:
        """
        Compute aggregated DistilBERT positive sentiment probability in [0, 1] for a movie.
        Returns: (sentiment_score_or_None, review_count, status_note)
        """
        cache_key = (int(movie_id), str(movie_title))
        if cache_key in self._movie_sentiment_cache:
            return self._movie_sentiment_cache[cache_key]

        reviews = self._get_movie_reviews(movie_id, movie_title)
        if not reviews:
            result = (None, 0, "No reviews available (Content-only score used)")
            self._movie_sentiment_cache[cache_key] = result
            return result

        if self.sentiment_predictor is None or not self.sentiment_predictor.is_fine_tuned_loaded:
            result = (None, len(reviews), "DistilBERT model not yet trained (Content-only score used)")
            self._movie_sentiment_cache[cache_key] = result
            return result

        predictions = self.sentiment_predictor.predict_reviews(reviews)
        if not predictions:
            result = (None, 0, "No valid review text available")
            self._movie_sentiment_cache[cache_key] = result
            return result

        avg_pos_score = float(np.mean([p["positive_score"] for p in predictions]))
        result = (round(avg_pos_score, 4), len(predictions), "Scored by Fine-Tuned DistilBERT")
        self._movie_sentiment_cache[cache_key] = result
        return result

    def recommend(
        self,
        movie_title: str,
        top_k: int = DEFAULT_TOP_K,
        candidate_pool_size: int = DEFAULT_CANDIDATE_POOL,
        alpha: Optional[float] = None,
        beta: Optional[float] = None
    ) -> Tuple[str, pd.DataFrame]:
        """
        Execute the full 10-step Hybrid Recommendation Pipeline:
        1. Resolve user movie title
        2. Retrieve top candidate movies via TF-IDF + Cosine Similarity
        3. Fetch actual available reviews per candidate
        4. Run fine-tuned DistilBERT sentiment inference
        5. Combine normalized content similarity and sentiment score via Alpha/Beta weights
        6. Rank and return top-K explainable recommendations
        """
        w_alpha = self.alpha if alpha is None else float(alpha)
        w_beta = self.beta if beta is None else float(beta)
        if not np.isclose(w_alpha + w_beta, 1.0, atol=1e-4):
            raise ValueError(f"Alpha ({w_alpha}) + Beta ({w_beta}) must equal 1.0.")

        pool_k = max(top_k, candidate_pool_size)
        resolved_title, candidates_df = self.content_recommender.recommend(movie_title, top_k=pool_k)

        sentiment_scores = []
        review_counts = []
        sentiment_statuses = []
        final_scores = []

        for _, row in candidates_df.iterrows():
            content_norm = float(row["normalized_content_score"])
            sent_score, rev_count, status = self.compute_movie_sentiment(
                int(row["movie_id"]), str(row["title"])
            )

            if sent_score is not None:
                hybrid_score = (w_alpha * content_norm) + (w_beta * sent_score)
            else:
                # Missing sentiment policy: never fabricate review scores; rely on content similarity
                hybrid_score = content_norm

            sentiment_scores.append(sent_score)
            review_counts.append(rev_count)
            sentiment_statuses.append(status)
            final_scores.append(round(float(hybrid_score), 4))

        candidates_df["sentiment_score"] = sentiment_scores
        candidates_df["review_count"] = review_counts
        candidates_df["sentiment_status"] = sentiment_statuses
        candidates_df["final_hybrid_score"] = final_scores

        ranked_df = candidates_df.sort_values(
            by=["final_hybrid_score", "raw_cosine_similarity"],
            ascending=[False, False]
        ).reset_index(drop=True)

        ranked_df["hybrid_rank"] = range(1, len(ranked_df) + 1)
        ranked_df["rank_change"] = ranked_df["content_rank"] - ranked_df["hybrid_rank"]

        return resolved_title, ranked_df.head(top_k).copy()
