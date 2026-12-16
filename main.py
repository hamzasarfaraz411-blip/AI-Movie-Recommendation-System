"""
Main CLI Entry Point for the AI-Based Hybrid Movie Recommendation System.

Usage Examples (in VS Code Terminal on Windows 10):
    python main.py --mode info
    python main.py --mode prepare
    python main.py --mode train --train_samples 2000 --eval_samples 1000 --epochs 1
    python main.py --mode evaluate
    python main.py --mode recommend --movie "Inception" --top_k 10
    streamlit run app/app.py
"""

import argparse
import json
import subprocess
import sys

from src.config import (
    DEFAULT_TRAIN_SAMPLES,
    DEFAULT_EVAL_SAMPLES,
    NUM_EPOCHS,
    BATCH_SIZE,
    LEARNING_RATE,
    MAX_TOKEN_LENGTH,
    DEFAULT_ALPHA,
    DEFAULT_BETA,
    DEFAULT_TOP_K,
    get_hardware_summary,
    ensure_directories
)
from src.data_preprocessing import load_and_preprocess_all
from src.dataset_downloader import prepare_all_datasets
from src.content_recommender import ContentBasedRecommender
from src.sentiment_analysis import train_distilbert_sentiment_model, SentimentPredictor
from src.hybrid_recommender import HybridMovieRecommender
from src.evaluation import evaluate_recommendation_models


def run_info() -> None:
    """Display detected Windows 10 CPU/GPU hardware and recommended training settings."""
    hw = get_hardware_summary()
    print("\n=== Hardware & Environment Diagnostics ===")
    for k, v in hw.items():
        print(f"  {k:28s}: {v}")
    print("==========================================\n")


def run_prepare(skip_imdb: bool = False) -> None:
    """Clean movie/review CSVs and optionally download IMDb dataset via Hugging Face."""
    prepare_all_datasets(download_imdb=not skip_imdb)


def run_train(args) -> None:
    """Fine-tune DistilBERT locally in VS Code and save model + tokenizer + plots."""
    train_samples = None if args.train_samples <= 0 else args.train_samples
    eval_samples = None if args.eval_samples <= 0 else args.eval_samples
    summary = train_distilbert_sentiment_model(
        train_samples=train_samples,
        eval_samples=eval_samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_length=args.max_length
    )
    print("\n=== Fine-Tuning Summary ===")
    print(json.dumps(summary, indent=4))


def run_recommend(movie_title: str, top_k: int, alpha: float, beta: float) -> None:
    """Generate Hybrid (TF-IDF + Fine-Tuned DistilBERT) recommendations from CLI."""
    movies_df, reviews_df = load_and_preprocess_all(save_processed=False)
    cb = ContentBasedRecommender()
    if not cb.load():
        cb.fit(movies_df, save_artifacts=True)

    predictor = SentimentPredictor()
    if not predictor.is_fine_tuned_loaded:
        print("[Warning] Fine-tuned DistilBERT weights not found in `models/sentiment_model/`.")
        print("          Running in Content-Only fallback mode until `python main.py --mode train` is executed.\n")

    hybrid = HybridMovieRecommender(
        content_recommender=cb,
        reviews_df=reviews_df,
        sentiment_predictor=predictor,
        alpha=alpha,
        beta=beta
    )
    resolved_title, recs = hybrid.recommend(movie_title, top_k=top_k, alpha=alpha, beta=beta)
    print(f"\nTop-{top_k} Hybrid Recommendations for '{resolved_title}' (Alpha={alpha}, Beta={beta}):\n")
    display_cols = [
        "hybrid_rank", "content_rank", "title",
        "normalized_content_score", "sentiment_score",
        "review_count", "final_hybrid_score", "sentiment_status"
    ]
    print(recs[display_cols].to_string(index=False))


def run_evaluate(alpha: float, beta: float) -> None:
    """Evaluate Content-Based vs. Hybrid Recommender on Precision@K, Recall@K, and NDCG@K."""
    movies_df, reviews_df = load_and_preprocess_all(save_processed=True)
    cb = ContentBasedRecommender().fit(movies_df, save_artifacts=True)
    predictor = SentimentPredictor()
    hybrid = HybridMovieRecommender(
        content_recommender=cb,
        reviews_df=reviews_df,
        sentiment_predictor=predictor,
        alpha=alpha,
        beta=beta
    )
    results_df = evaluate_recommendation_models(movies_df, cb, hybrid, k_values=[5, 10])
    print("\n=== Recommendation Ranking Evaluation (Content-Based vs. Hybrid) ===")
    print(results_df.to_string(index=False))
    print("\nSaved results to `results/evaluation_results.csv` and `results/graphs/recommendation_comparison.png`.")


def main() -> None:
    ensure_directories()
    parser = argparse.ArgumentParser(description="AI-Based Hybrid Movie Recommendation System CLI")
    parser.add_argument(
        "--mode",
        type=str,
        default="info",
        choices=["info", "prepare", "train", "evaluate", "recommend", "app"],
        help="Execution mode: info | prepare | train | evaluate | recommend | app"
    )
    parser.add_argument("--movie", type=str, default="Inception", help="Seed movie title for --mode recommend")
    parser.add_argument("--top_k", type=int, default=DEFAULT_TOP_K, help="Number of recommendations to display")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="Weight for Content Similarity (default 0.65)")
    parser.add_argument("--beta", type=float, default=DEFAULT_BETA, help="Weight for Sentiment Score (default 0.35)")
    parser.add_argument("--train_samples", type=int, default=DEFAULT_TRAIN_SAMPLES, help="IMDb train samples (0 for full 25,000)")
    parser.add_argument("--eval_samples", type=int, default=DEFAULT_EVAL_SAMPLES, help="IMDb eval samples (0 for full 25,000)")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS, help="Fine-tuning epochs (default 1)")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Batch size (default 8)")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Learning rate (default 2e-5)")
    parser.add_argument("--max_length", type=int, default=MAX_TOKEN_LENGTH, help="Max token length (default 256)")
    parser.add_argument("--skip_imdb", action="store_true", help="Skip downloading IMDb dataset during --mode prepare")

    args = parser.parse_args()

    if args.mode == "info":
        run_info()
    elif args.mode == "prepare":
        run_prepare(skip_imdb=args.skip_imdb)
    elif args.mode == "train":
        run_train(args)
    elif args.mode == "evaluate":
        run_evaluate(alpha=args.alpha, beta=args.beta)
    elif args.mode == "recommend":
        run_recommend(args.movie, top_k=args.top_k, alpha=args.alpha, beta=args.beta)
    elif args.mode == "app":
        subprocess.run([sys.executable, "-m", "streamlit", "run", "app/app.py"], check=True)


if __name__ == "__main__":
    main()
