# ============================================================
# app.py  —  Streamlit front-end for MBTI Movie Recommender
# ============================================================
# Run:  streamlit run app.py
# Requires: pip install streamlit pandas numpy scikit-learn joblib pyarrow
# ============================================================

import os
import numpy as np
import pandas as pd
import streamlit as st

from recommendation_system import (
    load_data,
    clean_data,
    build_movie_tag_matrix,
    build_genre_matrix,
    build_combined_feature_matrix,
    build_mbti_tfidf_profiles,
    recommend,
    MBTI_GENRE_PREFS,
    MBTI_TAG_KEYWORDS,
)

# ────────────────────────────────────────────────────────────
# Page config
# ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MBTI Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ────────────────────────────────────────────────────────────
# Custom CSS tweaks
# ────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .rec-card {
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 10px;
        background: rgba(255,255,255,0.03);
    }
    .score-pill {
        display: inline-block;
        background: #4f46e5;
        color: white;
        border-radius: 20px;
        padding: 2px 10px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .genre-tag {
        display: inline-block;
        background: rgba(79,70,229,0.18);
        color: #818cf8;
        border-radius: 12px;
        padding: 1px 8px;
        font-size: 0.74rem;
        margin: 2px 2px 0 0;
    }
</style>
""", unsafe_allow_html=True)


# ────────────────────────────────────────────────────────────
# Data loading  (cached so it runs only once)
# ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading datasets — this takes ~30 s on first run …")
def load_everything():
    """Load, clean, and featurise.  Cached for the session."""

    # Try to load pre-built parquet artefacts first (fast path)
    if all(
        os.path.exists(f)
        for f in ["feature_matrix.parquet", "tfidf_profiles.parquet", "movies_clean.parquet"]
    ):
        feat_matrix    = pd.read_parquet("feature_matrix.parquet")
        tfidf_profiles = pd.read_parquet("tfidf_profiles.parquet")
        movies         = pd.read_parquet("movies_clean.parquet")

        # Still need ratings for scoring
        _, ratings, _, _, _, _, _ = load_data()
        from recommendation_system import clean_ratings
        ratings = clean_ratings(ratings)

    else:
        # Full build path
        movies, ratings, tags, genome_scores, genome_tags, links, mbti = load_data()
        movies, ratings, genome, mbti = clean_data(
            movies, ratings, tags, genome_scores, genome_tags, mbti
        )
        tag_matrix     = build_movie_tag_matrix(genome)
        genre_matrix   = build_genre_matrix(movies)
        feat_matrix    = build_combined_feature_matrix(tag_matrix, genre_matrix)
        tfidf_profiles, _ = build_mbti_tfidf_profiles(mbti)

    return feat_matrix, movies, ratings, tfidf_profiles


feat_matrix, movies, ratings, tfidf_profiles = load_everything()


# ────────────────────────────────────────────────────────────
# MBTI type descriptions shown in the UI
# ────────────────────────────────────────────────────────────
MBTI_DESC = {
    "INTJ": "Architect — strategic, imaginative, determined.",
    "INTP": "Logician — inventive, curious, objective.",
    "ENTJ": "Commander — bold, strategic, natural leader.",
    "ENTP": "Debater — quick, clever, loves mental sparring.",
    "INFJ": "Advocate — insightful, principled, creative.",
    "INFP": "Mediator — idealistic, empathetic, deep thinker.",
    "ENFJ": "Protagonist — charismatic, inspiring, altruistic.",
    "ENFP": "Campaigner — enthusiastic, creative, free spirit.",
    "ISTJ": "Logistician — reliable, practical, fact-driven.",
    "ISFJ": "Defender — caring, loyal, detail-oriented.",
    "ESTJ": "Executive — organised, direct, values tradition.",
    "ESFJ": "Consul — warm, social, people-focused.",
    "ISTP": "Virtuoso — bold, practical, expert with tools.",
    "ISFP": "Adventurer — artistic, curious, flexible.",
    "ESTP": "Entrepreneur — smart, energetic, loves risk.",
    "ESFP": "Entertainer — spontaneous, fun, bold performer.",
}


# ────────────────────────────────────────────────────────────
# Sidebar — controls
# ────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")

    mbti_type = st.selectbox(
        "Your MBTI Type",
        options=list(MBTI_GENRE_PREFS.keys()),
        format_func=lambda x: f"{x} — {MBTI_DESC[x].split(' — ')[0]}",
    )

    st.caption(MBTI_DESC[mbti_type])
    st.divider()

    top_n = st.slider("Number of recommendations", min_value=5, max_value=25, value=10)
    min_rating = st.slider("Minimum average rating ⭐", 1.0, 5.0, 3.2, 0.1)
    min_votes  = st.slider("Minimum number of ratings", 10, 500, 50, 10)

    st.divider()
    content_w = st.slider("Content weight",    0.0, 1.0, 0.55, 0.05)
    rating_w  = st.slider("Rating weight",     0.0, 1.0, 0.35, 0.05)
    pop_w     = st.slider("Popularity weight", 0.0, 1.0, 0.10, 0.05)

    total_w = content_w + rating_w + pop_w
    if abs(total_w - 1.0) > 0.01:
        st.warning(f"Weights sum to {total_w:.2f} (should be 1.0). Normalising.")
        content_w /= total_w
        rating_w  /= total_w
        pop_w     /= total_w

    st.divider()
    run_btn = st.button("🎬 Get Recommendations", type="primary", use_container_width=True)


# ────────────────────────────────────────────────────────────
# Main area — header
# ────────────────────────────────────────────────────────────
st.title("🎬 MBTI Movie Recommender")
st.markdown(
    "Combines **content-based filtering** (genome tag vectors), "
    "**collaborative filtering** (SVD), and **MBTI personality NLP profiling** "
    "to recommend movies tailored to your personality type."
)
st.divider()

# Personality card
col_info, col_tags = st.columns([1, 1])
with col_info:
    st.subheader(f"{mbti_type} — {MBTI_DESC[mbti_type].split(' — ')[0]}")
    st.write(MBTI_DESC[mbti_type].split(" — ", 1)[1])
    genres_pref = MBTI_GENRE_PREFS[mbti_type]
    st.markdown("**Preferred genres:**")
    st.markdown(" ".join(f'<span class="genre-tag">{g}</span>' for g in genres_pref),
                unsafe_allow_html=True)

with col_tags:
    kws = MBTI_TAG_KEYWORDS[mbti_type]
    st.subheader("Personality keywords")
    st.markdown(" ".join(f'<span class="genre-tag">{k}</span>' for k in kws),
                unsafe_allow_html=True)

st.divider()


# ────────────────────────────────────────────────────────────
# Recommendations
# ────────────────────────────────────────────────────────────
if run_btn:
    with st.spinner(f"Finding the best movies for {mbti_type} …"):
        recs = recommend(
            mbti_type,
            feat_matrix,
            movies,
            ratings,
            tfidf_profiles=tfidf_profiles,
            top_n=top_n,
            min_avg_rating=min_rating,
            min_n_ratings=min_votes,
            content_weight=content_w,
            rating_weight=rating_w,
            popularity_weight=pop_w,
        )

    if recs.empty:
        st.warning("No movies matched with the current filters. Try lowering the thresholds.")
    else:
        st.subheader(f"Top {len(recs)} movies for **{mbti_type}**")

        # Summary metrics
        m1, m2, m3 = st.columns(3)
        m1.metric("Recommendations", len(recs))
        m2.metric("Avg rating", f"{recs['avg_rating'].mean():.2f} ⭐")
        m3.metric("Top score", f"{recs['final_score'].max():.4f}")

        st.divider()

        # Recommendation cards
        for rank, (_, row) in enumerate(recs.iterrows(), 1):
            title  = row["title_clean"] or "Unknown"
            year   = str(int(row["year"])) if pd.notna(row.get("year")) else "?"
            genres = row["genres"] or ""
            rating = row["avg_rating"]
            n_rat  = int(row["n_ratings"])
            score  = row["final_score"]

            genre_tags_html = " ".join(
                f'<span class="genre-tag">{g}</span>'
                for g in genres.split("|") if g
            )

            stars = "⭐" * int(round(rating))

            card_html = f"""
            <div class="rec-card">
                <div style="display:flex;justify-content:space-between;align-items:flex-start;">
                    <div>
                        <strong style="font-size:1.05rem;">#{rank} &nbsp;{title}</strong>
                        &nbsp;<span style="color:gray;font-size:0.85rem;">({year})</span>
                    </div>
                    <span class="score-pill">score {score:.4f}</span>
                </div>
                <div style="margin:6px 0 4px 0;">{genre_tags_html}</div>
                <div style="font-size:0.82rem;color:gray;">
                    {stars}&nbsp;{rating:.2f} &nbsp;·&nbsp; {n_rat:,} ratings
                </div>
            </div>
            """
            st.markdown(card_html, unsafe_allow_html=True)

        # Raw table (collapsible)
        with st.expander("📋 View as table"):
            display_df = recs.copy()
            display_df["avg_rating"] = display_df["avg_rating"].round(2)
            display_df["final_score"] = display_df["final_score"].round(4)
            st.dataframe(display_df, use_container_width=True, hide_index=True)

        # Download
        csv = recs.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download recommendations CSV",
            data=csv,
            file_name=f"recs_{mbti_type}.csv",
            mime="text/csv",
        )

else:
    st.info("👈 Configure your MBTI type in the sidebar and click **Get Recommendations**.")


# ────────────────────────────────────────────────────────────
# Footer
# ────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<small>Data: MovieLens ml-latest · MBTI 500 Kaggle dataset · "
    "Model: hybrid content-based + SVD + MBTI NLP profile</small>",
    unsafe_allow_html=True,
)
