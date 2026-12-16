# AI-Based Hybrid Movie Recommendation System (TF-IDF + Fine-Tuned DistilBERT)

**Author:** Muhammad Hamza Sarfraz (Roll No. 70176394) — Department of Computer Science, The University of Lahore  
**Environment:** Windows 10 + Visual Studio Code (Local CPU & CUDA GPU Compatible)

---

## 1. Project Overview

This system combines two complementary AI engines into an explainable hybrid movie recommender:

1. **Component A – Content-Based Filtering (`src/content_recommender.py`):**
   - Builds a weighted metadata soup (`genres`, `keywords`, `director`, `cast`, `overview`).
   - Applies unigram + bigram **TF-IDF Vectorization** (`max_features=10,000`, `sublinear_tf=True`) and **Cosine Similarity** to retrieve top-$N$ thematically similar candidate movies.
2. **Component B – Fine-Tuned DistilBERT Sentiment Classifier (`src/sentiment_analysis.py`):**
   - Fine-tunes `distilbert/distilbert-base-uncased` on the **IMDb Large Movie Review Dataset** (`stanfordnlp/imdb`, Maas et al., ACL 2011).
   - Predicts audience sentiment probabilities $P(\text{Positive} \mid r_i) \in [0, 1]$ across available candidate movie reviews.
3. **Hybrid Fusion Engine (`src/hybrid_recommender.py`):**
   - Computes normalized content similarity $\hat{S}_{\text{content}}(m)$ and mean DistilBERT positive sentiment $S_{\text{sent}}(m)$:
     $$\text{Final Score}(m) = \alpha \cdot \hat{S}_{\text{content}}(m) + \beta \cdot S_{\text{sent}}(m), \quad \alpha + \beta = 1.0$$
   - **Non-Fabrication Policy:** When a candidate movie has zero reviews in `data/reviews.csv`, the engine **never invents fake scores** and transparently falls back to $\hat{S}_{\text{content}}(m)$.

---

## 2. Folder Structure

```text
AI_Movie_Recommendation_System/
├── .vscode/                   # Preconfigured VS Code Python interpreter & F5 debug launch tasks
├── data/
│   ├── movies.csv             # 60 curated movies (drop full Kaggle TMDB 5000 CSVs into data/raw/ to auto-upgrade)
│   ├── reviews.csv            # 180 audience reviews across 45 movies (15 unreviewed to verify fallback)
│   └── processed/             # Cleaned CSV outputs
├── models/
│   ├── sentiment_model/       # Saved fine-tuned DistilBERT weights (created after training)
│   └── tokenizer/             # Saved DistilBERT WordPiece tokenizer (created after training)
├── src/
│   ├── config.py              # Central hyperparameters, paths & Windows CPU/GPU diagnostics
│   ├── dataset_downloader.py  # Downloads IMDb via Hugging Face & converts full TMDB 5000 CSVs
│   ├── data_preprocessing.py  # Text cleaning, deduplication & weighted metadata soup builder
│   ├── content_recommender.py # TF-IDF + Cosine Similarity engine
│   ├── sentiment_analysis.py  # DistilBERT fine-tuning, confusion matrix/loss plots & local inference
│   ├── hybrid_recommender.py  # Hybrid weighted fusion & explainable ranking
│   └── evaluation.py          # Precision@K, Recall@K, NDCG@K & classification metrics
├── app/
│   └── app.py                 # Interactive Streamlit Web Application
├── diagrams/                  # 4 editable .drawio diagrams + high-DPI .png exports
├── research_paper/            # IEEE two-column conference paper (.docx) with 30 verified references
├── results/                   # Baseline Colab JSON, confusion matrix, loss curve & evaluation CSV
├── notebooks/
│   └── model_experiments.ipynb
├── requirements.txt
├── README.md
└── main.py                    # Unified CLI entry point
```

---

## 3. Step-by-Step Windows 10 & VS Code Setup

### Step 1: Extract & Open in VS Code
1. Extract `AI_Movie_Recommendation_System.zip` to a clean folder (e.g., `C:\Projects\AI_Movie_Recommendation_System`).
2. Open **Visual Studio Code** -> **File** -> **Open Folder...** -> select `AI_Movie_Recommendation_System`.
3. Open the VS Code integrated terminal via `Ctrl + Shift + ~` (or **Terminal -> New Terminal**) and ensure it is using **Command Prompt (`cmd`)**.

### Step 2: Create & Activate Virtual Environment (`venv`)
Run these exact commands in the VS Code terminal:
```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
*(In VS Code, press `Ctrl + Shift + P` -> **Python: Select Interpreter** -> choose `.venv\Scripts\python.exe`.)*

### Step 3: Check Hardware (CPU vs. NVIDIA GPU)
```cmd
python main.py --mode info
```
- On a **Dell 10th Gen Intel Core i5 laptop (CPU mode)**, training the baseline **2,000 train / 1,000 eval** split for **1 epoch** (`max_length=256`, `batch_size=8`, `lr=2e-5`) takes approximately **12–20 minutes**.
- Training the full **25,000 train / 25,000 eval** IMDb dataset on CPU takes ~2.5–4 hours; keep the laptop plugged into AC power.

### Step 4: Prepare Datasets (Downloads IMDb Automatically)
```cmd
python main.py --mode prepare
```
- **Genuine Dataset Sources:**
  - **IMDb Large Movie Review Dataset (50,000 reviews):** Automatically downloaded via Hugging Face `datasets` (`stanfordnlp/imdb`, Maas et al., ACL 2011: https://ai.stanford.edu/~amaas/data/sentiment/).
  - **TMDB 5000 Movie Dataset (Optional Full Upgrade):** Download `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` from https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata into `data/raw/` and re-run `python main.py --mode prepare` to expand from 60 movies to ~4,800 movies.

### Step 5: Fine-Tune DistilBERT Locally in VS Code
Run the exact baseline experiment (2,000 train / 1,000 eval samples, 1 epoch):
```cmd
python main.py --mode train --train_samples 2000 --eval_samples 1000 --epochs 1
```
*(To train on the full 25,000 IMDb split instead, pass `--train_samples 0 --eval_samples 0`.)*

This automatically generates and saves:
- `models/sentiment_model/` (trained DistilBERT weights)
- `models/tokenizer/` (WordPiece tokenizer)
- `results/confusion_matrix.png`
- `results/training_validation_loss.png`
- `results/sentiment_metrics.json`

### Step 6: Evaluate Content-Based vs. Hybrid Recommender
```cmd
python main.py --mode evaluate
```
Generates `results/evaluation_results.csv` and `results/graphs/recommendation_comparison.png` comparing **Precision@K, Recall@K, and NDCG@K** ($K=5, 10$).

### Step 7: Run Recommendations (CLI or Streamlit Web App)
- **CLI Quick Test:**
  ```cmd
  python main.py --mode recommend --movie "Inception" --top_k 10
  ```
- **Launch Full Streamlit Web Interface:**
  ```cmd
  streamlit run app/app.py
  ```
