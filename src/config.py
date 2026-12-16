"""
Central Configuration Module for the AI-Based Hybrid Movie Recommendation System.
Manages file paths, hardware detection (Windows 10 CPU / CUDA GPU), and hyperparameters.
"""

from pathlib import Path
import os
import platform

# Project Root Directory (resolves automatically regardless of where the folder is extracted)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data Directories & Files
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MOVIES_CSV = DATA_DIR / "movies.csv"
REVIEWS_CSV = DATA_DIR / "reviews.csv"
PROCESSED_MOVIES_CSV = PROCESSED_DATA_DIR / "movies_cleaned.csv"
PROCESSED_REVIEWS_CSV = PROCESSED_DATA_DIR / "reviews_cleaned.csv"

# Model Artifact Directories
MODELS_DIR = PROJECT_ROOT / "models"
SENTIMENT_MODEL_DIR = MODELS_DIR / "sentiment_model"
TOKENIZER_DIR = MODELS_DIR / "tokenizer"
TFIDF_ARTIFACTS_PATH = MODELS_DIR / "tfidf_artifacts.joblib"

# Results & Visualization Directories
RESULTS_DIR = PROJECT_ROOT / "results"
GRAPHS_DIR = RESULTS_DIR / "graphs"
EVALUATION_RESULTS_CSV = RESULTS_DIR / "evaluation_results.csv"
SENTIMENT_METRICS_JSON = RESULTS_DIR / "sentiment_metrics.json"
CONFUSION_MATRIX_PNG = RESULTS_DIR / "confusion_matrix.png"
LOSS_CURVE_PNG = RESULTS_DIR / "training_validation_loss.png"
BASELINE_COLAB_JSON = RESULTS_DIR / "baseline_colab_results.json"

# Component A: Content-Based Filtering (TF-IDF + Cosine Similarity) Parameters
TFIDF_MAX_FEATURES = 10000
TFIDF_NGRAM_RANGE = (1, 2)
DEFAULT_CANDIDATE_POOL = 25
DEFAULT_TOP_K = 10

# Component B: Fine-Tuned DistilBERT Sentiment Analysis Parameters
# Matches previous Google Colab baseline experiment settings by default
PRETRAINED_MODEL_NAME = "distilbert/distilbert-base-uncased"
IMDB_DATASET_NAME = "stanfordnlp/imdb"
MAX_TOKEN_LENGTH = 256
LEARNING_RATE = 2e-5
BATCH_SIZE = 8
NUM_EPOCHS = 1
WEIGHT_DECAY = 0.01
RANDOM_SEED = 42

# Sample sizes (2,000 train / 1,000 eval matches baseline; set to None or 25000 for full IMDb)
DEFAULT_TRAIN_SAMPLES = 2000
DEFAULT_EVAL_SAMPLES = 1000

# Hybrid Fusion Formula Weights: Final Score = (ALPHA * Content_Sim) + (BETA * Sentiment_Score)
DEFAULT_ALPHA = 0.65
DEFAULT_BETA = 0.35


def ensure_directories() -> None:
    """Create all required project directories if they do not exist."""
    for directory in [
        DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR,
        MODELS_DIR, SENTIMENT_MODEL_DIR, TOKENIZER_DIR,
        RESULTS_DIR, GRAPHS_DIR
    ]:
        directory.mkdir(parents=True, exist_ok=True)


def get_hardware_summary() -> dict:
    """
    Detect available CPU/GPU hardware on Windows 10 and return recommended PyTorch settings.
    """
    info = {
        "os": f"{platform.system()} {platform.release()}",
        "processor": platform.processor() or "Unknown CPU",
        "cpu_cores": os.cpu_count() or 4,
        "cuda_available": False,
        "device": "cpu",
        "gpu_name": "None (CPU Mode)",
        "recommended_batch_size": 8,
        "estimated_time_2k_samples": "~12-20 minutes on Intel Core i5 CPU (or ~1-2 min on NVIDIA GPU)"
    }
    try:
        import torch
        if torch.cuda.is_available():
            info["cuda_available"] = True
            info["device"] = "cuda"
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["recommended_batch_size"] = 16
            info["estimated_time_2k_samples"] = "~1-2 minutes on NVIDIA CUDA GPU"
    except ImportError:
        pass
    return info
