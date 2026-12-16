"""
Evaluation Suite for the AI-Based Hybrid Movie Recommendation System.
Clearly separates:
1. Sentiment Classification Evaluation (Accuracy, Precision, Recall, F1-Score)
2. Recommendation Ranking Evaluation (Precision@K, Recall@K, NDCG@K)
   comparing Original Content-Based Filtering vs. Final Hybrid Recommender.
"""

import json
from typing import List, Set, Dict, Optional
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    EVALUATION_RESULTS_CSV,
    SENTIMENT_METRICS_JSON,
    BASELINE_COLAB_JSON,
    GRAPHS_DIR,
    ensure_directories
)


def precision_at_k(recommended_ids: List[int], relevant_ids: Set[int], k: int) -> float:
    """Compute Precision@K: fraction of top-K recommended items that are relevant."""
    if k <= 0:
        return 0.0
    top_k = recommended_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for item_id in top_k if item_id in relevant_ids)
    return hits / float(k)


def recall_at_k(recommended_ids: List[int], relevant_ids: Set[int], k: int) -> float:
    """Compute Recall@K: fraction of all relevant items retrieved in top-K."""
    if not relevant_ids:
        return 0.0
    top_k = recommended_ids[:k]
    hits = sum(1 for item_id in top_k if item_id in relevant_ids)
    return hits / float(len(relevant_ids))


def ndcg_at_k(recommended_ids: List[int], relevance_grades: Dict[int, float], k: int) -> float:
    """
    Compute Normalized Discounted Cumulative Gain (NDCG@K) using graded relevance
    (combining shared genre overlap and audience approval rating).
    """
    top_k = recommended_ids[:k]
    dcg = 0.0
    for rank_idx, item_id in enumerate(top_k):
        rel = relevance_grades.get(item_id, 0.0)
        dcg += rel / np.log2(rank_idx + 2)

    ideal_rels = sorted(relevance_grades.values(), reverse=True)[:k]
    idcg = sum(rel / np.log2(idx + 2) for idx, rel in enumerate(ideal_rels))
    if idcg == 0.0:
        return 0.0
    return float(dcg / idcg)


def build_ground_truth_relevance(movies_df: pd.DataFrame, seed_row: pd.Series) -> tuple:
    """
    Construct objective ground-truth relevance for offline ranking evaluation:
    A candidate movie is considered relevant if it shares at least one primary genre
    with the seed movie AND achieves high audience reception (vote_average >= 7.8).
    Graded relevance weights genre Jaccard similarity + normalized audience rating.
    """
    seed_id = int(seed_row["movie_id"])
    seed_genres = set(str(seed_row.get("genres_clean", seed_row.get("genres", ""))).lower().split())

    relevant_ids = set()
    relevance_grades = {}

    for _, row in movies_df.iterrows():
        cid = int(row["movie_id"])
        if cid == seed_id:
            continue
        cand_genres = set(str(row.get("genres_clean", row.get("genres", ""))).lower().split())
        overlap = len(seed_genres.intersection(cand_genres))
        union = max(1, len(seed_genres.union(cand_genres)))
        jaccard = overlap / union
        vote_avg = float(row.get("vote_average", 0.0))

        # Graded relevance combines thematic genre overlap and audience quality
        grade = (0.6 * jaccard) + (0.4 * (vote_avg / 10.0)) if overlap > 0 else 0.0
        relevance_grades[cid] = grade

        if overlap >= 1 and vote_avg >= 7.8:
            relevant_ids.add(cid)

    return relevant_ids, relevance_grades


def evaluate_recommendation_models(
    movies_df: pd.DataFrame,
    content_recommender,
    hybrid_recommender,
    k_values: List[int] = [5, 10],
    max_queries: int = 25
) -> pd.DataFrame:
    """
    Evaluate and compare Content-Based Recommender vs. Hybrid Recommender
    across Precision@K, Recall@K, and NDCG@K, saving results to CSV and PNG charts.
    """
    ensure_directories()
    sample_movies = movies_df.head(min(max_queries, len(movies_df)))

    records = []
    for k in k_values:
        cb_p, cb_r, cb_ndcg = [], [], []
        hy_p, hy_r, hy_ndcg = [], [], []

        for _, seed_row in sample_movies.iterrows():
            title = str(seed_row["title"])
            rel_ids, rel_grades = build_ground_truth_relevance(movies_df, seed_row)
            if not rel_ids:
                continue

            _, cb_df = content_recommender.recommend(title, top_k=k)
            _, hy_df = hybrid_recommender.recommend(title, top_k=k, candidate_pool_size=max(20, k * 2))

            cb_ids = cb_df["movie_id"].astype(int).tolist()
            hy_ids = hy_df["movie_id"].astype(int).tolist()

            cb_p.append(precision_at_k(cb_ids, rel_ids, k))
            cb_r.append(recall_at_k(cb_ids, rel_ids, k))
            cb_ndcg.append(ndcg_at_k(cb_ids, rel_grades, k))

            hy_p.append(precision_at_k(hy_ids, rel_ids, k))
            hy_r.append(recall_at_k(hy_ids, rel_ids, k))
            hy_ndcg.append(ndcg_at_k(hy_ids, rel_grades, k))

        records.append({
            "Model": "Content-Based (TF-IDF + Cosine)",
            "K": k,
            "Precision@K": round(float(np.mean(cb_p)), 4),
            "Recall@K": round(float(np.mean(cb_r)), 4),
            "NDCG@K": round(float(np.mean(cb_ndcg)), 4),
            "Evaluated_Queries": len(cb_p)
        })
        records.append({
            "Model": "Hybrid (TF-IDF + DistilBERT)",
            "K": k,
            "Precision@K": round(float(np.mean(hy_p)), 4),
            "Recall@K": round(float(np.mean(hy_r)), 4),
            "NDCG@K": round(float(np.mean(hy_ndcg)), 4),
            "Evaluated_Queries": len(hy_p)
        })

    results_df = pd.DataFrame(records)
    results_df.to_csv(EVALUATION_RESULTS_CSV, index=False)
    _plot_ranking_comparison(results_df)
    return results_df


def _plot_ranking_comparison(results_df: pd.DataFrame) -> None:
    """Save bar chart comparing Content-Based vs. Hybrid Recommender at K=10."""
    k10 = results_df[results_df["K"] == results_df["K"].max()]
    if k10.empty:
        return

    metrics = ["Precision@K", "Recall@K", "NDCG@K"]
    cb_vals = [float(k10[k10["Model"].str.startswith("Content")][m].values[0]) for m in metrics]
    hy_vals = [float(k10[k10["Model"].str.startswith("Hybrid")][m].values[0]) for m in metrics]

    x = np.arange(len(metrics))
    width = 0.35

    plt.figure(figsize=(7.5, 4.5))
    plt.bar(x - width / 2, cb_vals, width, label="Content-Based (TF-IDF)", color="#4c78a8")
    plt.bar(x + width / 2, hy_vals, width, label="Hybrid (TF-IDF + DistilBERT)", color="#f58518")
    plt.xticks(x, [f"{m.replace('@K', '')}@{int(k10['K'].values[0])}" for m in metrics])
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("Recommendation Quality Comparison: Content-Based vs. Hybrid")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "recommendation_comparison.png", dpi=300)
    plt.close()


def load_all_evaluation_summaries() -> dict:
    """Load baseline Colab metrics, local DistilBERT metrics, and recommendation evaluation CSV."""
    summary = {"colab_baseline": None, "local_sentiment": None, "ranking_table": None}
    if BASELINE_COLAB_JSON.exists():
        summary["colab_baseline"] = json.loads(BASELINE_COLAB_JSON.read_text(encoding="utf-8"))
    if SENTIMENT_METRICS_JSON.exists():
        summary["local_sentiment"] = json.loads(SENTIMENT_METRICS_JSON.read_text(encoding="utf-8"))
    if EVALUATION_RESULTS_CSV.exists():
        summary["ranking_table"] = pd.read_csv(EVALUATION_RESULTS_CSV)
    return summary
