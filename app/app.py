"""
Interactive Streamlit Application for the AI-Based Hybrid Movie Recommendation System.
Run locally in VS Code terminal via:
    streamlit run app/app.py
"""

import sys
from pathlib import Path

# Ensure project root is on sys.path when invoked via `streamlit run app/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd

from src.config import (
    DEFAULT_ALPHA,
    DEFAULT_TOP_K,
    CONFUSION_MATRIX_PNG,
    LOSS_CURVE_PNG,
    GRAPHS_DIR,
    get_hardware_summary
)
from src.data_preprocessing import load_and_preprocess_all
from src.content_recommender import ContentBasedRecommender
from src.sentiment_analysis import SentimentPredictor
from src.hybrid_recommender import HybridMovieRecommender
from src.evaluation import load_all_evaluation_summaries

st.set_page_config(
    page_title="AI Hybrid Movie Recommender",
    page_icon="🎬",
    layout="wide"
)


@st.cache_resource
def initialize_engine():
    movies_df, reviews_df = load_and_preprocess_all(save_processed=False)
    cb_engine = ContentBasedRecommender()
    if not cb_engine.load():
        cb_engine.fit(movies_df, save_artifacts=True)
    sentiment_engine = SentimentPredictor()
    return movies_df, reviews_df, cb_engine, sentiment_engine


movies_df, reviews_df, cb_engine, sentiment_engine = initialize_engine()

# Sidebar Configuration
st.sidebar.title("⚙️ Hybrid Engine Controls")
st.sidebar.markdown("**Scoring Formula:**")
st.sidebar.latex(r"\text{Score} = \alpha \cdot S_{\text{content}} + \beta \cdot S_{\text{sentiment}}")

alpha = st.sidebar.slider("Alpha (Content Similarity Weight)", 0.0, 1.0, float(DEFAULT_ALPHA), 0.05)
beta = round(1.0 - alpha, 2)
st.sidebar.info(f"**Beta (DistilBERT Sentiment Weight):** `{beta:.2f}`")
top_k = st.sidebar.slider("Number of Recommendations (Top-K)", 3, 15, int(DEFAULT_TOP_K))

st.sidebar.markdown("---")
st.sidebar.subheader("🖥️ System & Model Status")
hw = get_hardware_summary()
st.sidebar.write(f"**Compute Device:** `{hw['device'].upper()}`")
if sentiment_engine.is_fine_tuned_loaded:
    st.sidebar.success("Fine-Tuned DistilBERT Loaded (`models/sentiment_model`)")
else:
    st.sidebar.warning(
        "Fine-tuned DistilBERT weights not found yet. "
        "Run `python main.py --mode train` in VS Code terminal to activate sentiment re-ranking."
    )

# Main Header
st.title("🎬 AI-Based Hybrid Movie Recommendation System")
st.caption("Combining TF-IDF Content-Based Filtering with Fine-Tuned DistilBERT Audience Sentiment Analysis")

tab1, tab2, tab3 = st.tabs([
    "🍿 Hybrid Movie Recommender",
    "💬 Live Review Sentiment Analyzer",
    "📊 Model & Evaluation Metrics"
])

# ---------------------------------------------------------
# TAB 1: Hybrid Recommendation Engine
# ---------------------------------------------------------
with tab1:
    movie_titles = sorted(movies_df["title"].tolist())
    default_idx = movie_titles.index("Inception") if "Inception" in movie_titles else 0

    col_sel, col_btn = st.columns([4, 1])
    with col_sel:
        selected_movie = st.selectbox("Select a Movie You Enjoyed:", movie_titles, index=default_idx)
    with col_btn:
        st.write("")
        st.write("")
        run_btn = st.button("Recommend Movies", type="primary", use_container_width=True)

    seed_info = movies_df[movies_df["title"] == selected_movie].iloc[0]
    with st.expander(f"Selected Movie Details: {selected_movie}", expanded=False):
        st.write(f"**Genres:** {seed_info['genres']} | **Director:** {seed_info['director']} | **Release:** {seed_info['release_date']}")
        st.write(f"**Overview:** {seed_info['overview']}")

    hybrid_engine = HybridMovieRecommender(
        content_recommender=cb_engine,
        reviews_df=reviews_df,
        sentiment_predictor=sentiment_engine,
        alpha=alpha,
        beta=beta
    )

    _, cb_results = cb_engine.recommend(selected_movie, top_k=top_k)
    _, hybrid_results = hybrid_engine.recommend(selected_movie, top_k=top_k, alpha=alpha, beta=beta)

    st.subheader(f"Top-{top_k} Ranked Recommendations for '{selected_movie}'")
    col_hybrid, col_cb = st.columns(2)

    with col_hybrid:
        st.markdown(f"### 🌟 Hybrid Ranking ($\\alpha={alpha:.2f}, \\beta={beta:.2f}$)")
        for _, row in hybrid_results.iterrows():
            shift = int(row["rank_change"])
            shift_badge = f"⬆️ +{shift}" if shift > 0 else (f"⬇️ {shift}" if shift < 0 else "➖ 0")
            sent_disp = f"{row['sentiment_score']:.3f} ({int(row['review_count'])} reviews)" if pd.notna(row["sentiment_score"]) else "N/A (No reviews)"
            with st.container(border=True):
                st.markdown(f"**#{int(row['hybrid_rank'])} {row['title']}** &nbsp; `{shift_badge} vs Content`")
                st.caption(f"Genres: {row['genres']} | Director: {row['director']}")
                m1, m2, m3 = st.columns(3)
                m1.metric("Hybrid Score", f"{row['final_hybrid_score']:.3f}")
                m2.metric("Content Sim", f"{row['normalized_content_score']:.3f}")
                m3.metric("DistilBERT Sent.", sent_disp)

    with col_cb:
        st.markdown("### 📄 Baseline Content-Based Ranking (TF-IDF Only)")
        for _, row in cb_results.iterrows():
            with st.container(border=True):
                st.markdown(f"**#{int(row['content_rank'])} {row['title']}**")
                st.caption(f"Genres: {row['genres']} | Director: {row['director']}")
                c1, c2 = st.columns(2)
                c1.metric("Normalized Sim", f"{row['normalized_content_score']:.3f}")
                c2.metric("Raw Cosine", f"{row['raw_cosine_similarity']:.4f}")

# ---------------------------------------------------------
# TAB 2: Live DistilBERT Review Sentiment Analyzer
# ---------------------------------------------------------
with tab2:
    st.subheader("Test Fine-Tuned DistilBERT on Custom Movie Reviews")
    sample_text = st.text_area(
        "Enter one or more movie reviews (one per line):",
        value="An absolute masterpiece with breathtaking visuals and deeply moving performances.\n"
              "The storyline was painfully slow, predictable, and lacked emotional depth.",
        height=140
    )
    if st.button("Analyze Review Sentiment"):
        lines = [line.strip() for line in sample_text.splitlines() if line.strip()]
        if not sentiment_engine.is_fine_tuned_loaded:
            st.error("Fine-tuned DistilBERT model is not trained yet. Run `python main.py --mode train` first.")
        elif not lines:
            st.warning("Please enter at least one review.")
        else:
            preds = sentiment_engine.predict_reviews(lines)
            st.dataframe(pd.DataFrame(preds), use_container_width=True)

# ---------------------------------------------------------
# TAB 3: Experimental Results & Evaluation Dashboard
# ---------------------------------------------------------
with tab3:
    st.subheader("Experimental Results & Model Comparison")
    summaries = load_all_evaluation_summaries()

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("#### Previous Google Colab Baseline (Preserved)")
        if summaries["colab_baseline"]:
            st.json(summaries["colab_baseline"])

    with c_right:
        st.markdown("#### Local VS Code Fine-Tuned DistilBERT Metrics")
        if summaries["local_sentiment"]:
            st.json(summaries["local_sentiment"])
        else:
            st.info("Run `python main.py --mode train` in VS Code to generate local DistilBERT metrics.")

    st.markdown("---")
    st.markdown("#### Recommendation Ranking Comparison (Precision@K, Recall@K, NDCG@K)")
    if summaries["ranking_table"] is not None:
        st.dataframe(summaries["ranking_table"], use_container_width=True)
    else:
        st.info("Run `python main.py --mode evaluate` in VS Code to compute Precision@K, Recall@K, and NDCG@K.")

    img_cols = st.columns(3)
    if CONFUSION_MATRIX_PNG.exists():
        img_cols[0].image(str(CONFUSION_MATRIX_PNG), caption="DistilBERT Confusion Matrix")
    if LOSS_CURVE_PNG.exists():
        img_cols[1].image(str(LOSS_CURVE_PNG), caption="Training & Validation Loss")
    comp_png = GRAPHS_DIR / "recommendation_comparison.png"
    if comp_png.exists():
        img_cols[2].image(str(comp_png), caption="Content-Based vs. Hybrid Ranking")
