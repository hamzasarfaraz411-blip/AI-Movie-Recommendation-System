"""
Component B: Fine-Tuned DistilBERT Sentiment Analysis Model.
- Pretrained Backbone: `distilbert/distilbert-base-uncased`
- Dataset: IMDb Large Movie Review Dataset (`stanfordnlp/imdb`, binary Positive=1 / Negative=0)
- Supports local fine-tuning in VS Code (Windows 10 CPU or CUDA GPU) via Hugging Face `Trainer`,
  saves model + tokenizer locally, generates confusion matrix & training/validation loss curves,
  and performs fast local inference without retraining on startup.
"""

import inspect
import json
from pathlib import Path
from typing import List, Dict, Optional
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)

from src.config import (
    PRETRAINED_MODEL_NAME,
    IMDB_DATASET_NAME,
    MAX_TOKEN_LENGTH,
    LEARNING_RATE,
    BATCH_SIZE,
    NUM_EPOCHS,
    WEIGHT_DECAY,
    RANDOM_SEED,
    DEFAULT_TRAIN_SAMPLES,
    DEFAULT_EVAL_SAMPLES,
    SENTIMENT_MODEL_DIR,
    TOKENIZER_DIR,
    SENTIMENT_METRICS_JSON,
    CONFUSION_MATRIX_PNG,
    LOSS_CURVE_PNG,
    ensure_directories,
    get_hardware_summary
)
from src.data_preprocessing import clean_review_text


def compute_classification_metrics(eval_pred) -> dict:
    """Compute Accuracy, Precision, Recall, and F1-Score for Hugging Face Trainer."""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0
    )
    acc = accuracy_score(labels, predictions)
    return {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, save_path: Path = CONFUSION_MATRIX_PNG) -> None:
    """Generate and save a clean confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative (0)", "Positive (1)"],
        yticklabels=["Negative (0)", "Positive (1)"]
    )
    plt.title("Fine-Tuned DistilBERT Confusion Matrix (IMDb Evaluation)")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_training_loss_curves(log_history: list, save_path: Path = LOSS_CURVE_PNG) -> None:
    """Plot training loss and validation loss across logged steps."""
    train_steps, train_losses = [], []
    eval_steps, eval_losses = [], []

    for entry in log_history:
        if "loss" in entry and "step" in entry:
            train_steps.append(entry["step"])
            train_losses.append(entry["loss"])
        if "eval_loss" in entry and "step" in entry:
            eval_steps.append(entry["step"])
            eval_losses.append(entry["eval_loss"])

    plt.figure(figsize=(7, 4.5))
    if train_steps:
        plt.plot(train_steps, train_losses, label="Training Loss", color="#1f77b4", linewidth=2)
    if eval_steps:
        plt.plot(eval_steps, eval_losses, label="Validation Loss", color="#d62728", marker="o", linewidth=2)

    plt.title("DistilBERT Fine-Tuning: Training vs. Validation Loss")
    plt.xlabel("Training Step")
    plt.ylabel("Cross-Entropy Loss")
    if train_steps or eval_steps:
        plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def train_distilbert_sentiment_model(
    train_samples: Optional[int] = DEFAULT_TRAIN_SAMPLES,
    eval_samples: Optional[int] = DEFAULT_EVAL_SAMPLES,
    epochs: int = NUM_EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    max_length: int = MAX_TOKEN_LENGTH,
    weight_decay: float = WEIGHT_DECAY,
    seed: int = RANDOM_SEED
) -> dict:
    """
    Fine-tune `distilbert/distilbert-base-uncased` on the IMDb Movie Review Dataset
    inside VS Code (automatically optimized for Windows 10 CPU or CUDA GPU).
    Saves the trained model to `models/sentiment_model/` and tokenizer to `models/tokenizer/`.
    """
    import torch
    from datasets import load_dataset
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        DataCollatorWithPadding,
        TrainingArguments,
        Trainer
    )

    ensure_directories()
    hw = get_hardware_summary()
    print("=" * 65)
    print("DistilBERT Fine-Tuning Pipeline (Local VS Code Execution)")
    print(f"Hardware Detected : {hw['device'].upper()} ({hw['gpu_name']})")
    print(f"Pretrained Model  : {PRETRAINED_MODEL_NAME}")
    print(f"Hyperparameters   : max_len={max_length}, lr={learning_rate}, batch={batch_size}, epochs={epochs}, wd={weight_decay}")
    print(f"Sample Split      : train={train_samples or 'FULL (25,000)'} | eval={eval_samples or 'FULL (25,000)'}")
    print("=" * 65)

    # 1. Load & shuffle IMDb dataset
    raw_datasets = load_dataset(IMDB_DATASET_NAME)
    train_ds = raw_datasets["train"].shuffle(seed=seed)
    eval_ds = raw_datasets["test"].shuffle(seed=seed)

    if train_samples is not None and train_samples < len(train_ds):
        train_ds = train_ds.select(range(train_samples))
    if eval_samples is not None and eval_samples < len(eval_ds):
        eval_ds = eval_ds.select(range(eval_samples))

    # 2. Preprocess text & initialize WordPiece tokenizer
    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_MODEL_NAME)

    def preprocess_and_tokenize(batch):
        cleaned_texts = [clean_review_text(t) for t in batch["text"]]
        return tokenizer(cleaned_texts, truncation=True, max_length=max_length)

    print("[Step 1/4] Tokenizing IMDb reviews...")
    tokenized_train = train_ds.map(preprocess_and_tokenize, batched=True, remove_columns=["text"])
    tokenized_eval = eval_ds.map(preprocess_and_tokenize, batched=True, remove_columns=["text"])
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # 3. Load DistilBERT sequence classification model
    print("[Step 2/4] Loading pretrained DistilBERT sequence classifier...")
    model = AutoModelForSequenceClassification.from_pretrained(
        PRETRAINED_MODEL_NAME,
        num_labels=2,
        id2label={0: "NEGATIVE", 1: "POSITIVE"},
        label2id={"NEGATIVE": 0, "POSITIVE": 1}
    )

    # 4. Configure TrainingArguments safely across Transformers 4.x / 5.x on Windows 10
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"

    training_kwargs = {
        "output_dir": str(SENTIMENT_MODEL_DIR / "checkpoints"),
        "learning_rate": learning_rate,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size,
        "num_train_epochs": epochs,
        "weight_decay": weight_decay,
        eval_key: "epoch",
        "save_strategy": "epoch",
        "logging_steps": 25,
        "load_best_model_at_end": True,
        "metric_for_best_model": "accuracy",
        "save_total_limit": 1,
        "seed": seed,
        "dataloader_num_workers": 0,  # Prevents Windows multiprocessing spawn issues
        "fp16": bool(torch.cuda.is_available()),
        "report_to": "none"
    }
    training_args = TrainingArguments(**training_kwargs)

    trainer_params = inspect.signature(Trainer.__init__).parameters
    tokenizer_arg = {"processing_class": tokenizer} if "processing_class" in trainer_params else {"tokenizer": tokenizer}

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        data_collator=data_collator,
        compute_metrics=compute_classification_metrics,
        **tokenizer_arg
    )

    print("[Step 3/4] Starting DistilBERT fine-tuning...")
    train_output = trainer.train()

    print("[Step 4/4] Evaluating fine-tuned model & saving artifacts...")
    eval_metrics = trainer.evaluate()
    pred_output = trainer.predict(tokenized_eval)
    y_true = pred_output.label_ids
    y_pred = np.argmax(pred_output.predictions, axis=-1)

    plot_confusion_matrix(y_true, y_pred, CONFUSION_MATRIX_PNG)
    plot_training_loss_curves(trainer.state.log_history, LOSS_CURVE_PNG)

    # Save final fine-tuned model and tokenizer locally for fast inference
    trainer.save_model(str(SENTIMENT_MODEL_DIR))
    tokenizer.save_pretrained(str(TOKENIZER_DIR))

    summary = {
        "model_name": PRETRAINED_MODEL_NAME,
        "device_used": hw["device"],
        "train_samples": len(tokenized_train),
        "eval_samples": len(tokenized_eval),
        "hyperparameters": {
            "max_token_length": max_length,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "epochs": epochs,
            "weight_decay": weight_decay
        },
        "global_steps": int(train_output.global_step),
        "train_loss": round(float(train_output.training_loss), 4),
        "eval_loss": round(float(eval_metrics.get("eval_loss", 0.0)), 4),
        "eval_accuracy": round(float(eval_metrics.get("eval_accuracy", 0.0)), 4),
        "eval_precision": round(float(eval_metrics.get("eval_precision", 0.0)), 4),
        "eval_recall": round(float(eval_metrics.get("eval_recall", 0.0)), 4),
        "eval_f1": round(float(eval_metrics.get("eval_f1", 0.0)), 4),
    }

    SENTIMENT_METRICS_JSON.write_text(json.dumps(summary, indent=4), encoding="utf-8")
    print(f"[Done] Saved fine-tuned model -> {SENTIMENT_MODEL_DIR}")
    print(f"[Done] Saved tokenizer        -> {TOKENIZER_DIR}")
    print(f"[Done] Saved metrics & plots  -> {SENTIMENT_METRICS_JSON}")
    return summary


class SentimentPredictor:
    """
    Loads the locally saved fine-tuned DistilBERT model and tokenizer for fast inference.
    Never triggers retraining during application execution.
    """

    def __init__(
        self,
        model_dir: Path = SENTIMENT_MODEL_DIR,
        tokenizer_dir: Path = TOKENIZER_DIR,
        max_length: int = MAX_TOKEN_LENGTH
    ):
        self.model_dir = Path(model_dir)
        self.tokenizer_dir = Path(tokenizer_dir)
        self.max_length = max_length
        self.model = None
        self.tokenizer = None
        self.device = "cpu"
        self.is_fine_tuned_loaded = False
        self._load_local_model()

    def _has_saved_weights(self) -> bool:
        if not self.model_dir.exists():
            return False
        has_weights = (self.model_dir / "model.safetensors").exists() or (self.model_dir / "pytorch_model.bin").exists()
        has_config = (self.model_dir / "config.json").exists()
        return has_weights and has_config

    def _load_local_model(self) -> None:
        if not self._has_saved_weights():
            self.is_fine_tuned_loaded = False
            return

        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        tok_source = str(self.tokenizer_dir) if (self.tokenizer_dir / "tokenizer_config.json").exists() else str(self.model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(tok_source)
        self.model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir))
        self.model.to(self.device)
        self.model.eval()
        self.is_fine_tuned_loaded = True

    def predict_reviews(self, reviews: List[str], batch_size: int = 16) -> List[Dict]:
        """
        Predict sentiment label and positive probability in [0, 1] for a list of movie reviews.
        """
        cleaned = [clean_review_text(r) for r in reviews if isinstance(r, str) and r.strip()]
        if not cleaned:
            return []

        if not self.is_fine_tuned_loaded:
            raise RuntimeError(
                "Fine-tuned DistilBERT model not found in `models/sentiment_model/`. "
                "Please run `python main.py --mode train` first."
            )

        import torch

        outputs_list = []
        with torch.no_grad():
            for start in range(0, len(cleaned), batch_size):
                batch_texts = cleaned[start:start + batch_size]
                encoded = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt"
                ).to(self.device)
                logits = self.model(**encoded).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()

                for text_item, prob_vec in zip(batch_texts, probs):
                    neg_prob = float(prob_vec[0])
                    pos_prob = float(prob_vec[1])
                    label = "POSITIVE" if pos_prob >= 0.5 else "NEGATIVE"
                    outputs_list.append({
                        "review_text": text_item,
                        "label": label,
                        "positive_score": round(pos_prob, 4),
                        "negative_score": round(neg_prob, 4),
                        "confidence": round(max(pos_prob, neg_prob), 4)
                    })
        return outputs_list
