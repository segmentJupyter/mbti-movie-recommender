#!/usr/bin/env python
# coding: utf-8

# In[1]:


# ============================================================
# MBTI-Powered Movie Recommendation System
# recommendation_system.py  —  core module
# ============================================================
# Dataset layout expected:
#   ./ml-latest/movies.csv
#   ./ml-latest/ratings.csv
#   ./ml-latest/tags.csv
#   ./ml-latest/genome-scores.csv
#   ./ml-latest/genome-tags.csv
#   ./ml-latest/links.csv
#   ./MBTI 500.csv
# ============================================================

import os, re, warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import joblib

warnings.filterwarnings("ignore")


# ============================================================
# STEP 1 — DATA LOADING
# ============================================================

def load_data(ml_path: str = "./ml-latest/", mbti_path: str = "./MBTI 500.csv"):
    """
    Load all raw CSV files.

    Returns
    -------
    movies, ratings, tags, genome_scores, genome_tags, links, mbti
        All as raw pandas DataFrames.
    """
    movies        = pd.read_csv(r"C:\Users\Sumana\Desktop\mbti-movie-recommender\ml-latest\movies.csv")
    ratings       = pd.read_csv(r"C:\Users\Sumana\Desktop\mbti-movie-recommender\ml-latest\ratings.csv").head(50000)
    tags          = pd.read_csv(r"C:\Users\Sumana\Desktop\mbti-movie-recommender\ml-latest\tags.csv")
    genome_scores = pd.read_csv(r"C:\Users\Sumana\Desktop\mbti-movie-recommender\ml-latest\genome-scores.csv")
    genome_tags   = pd.read_csv(r"C:\Users\Sumana\Desktop\mbti-movie-recommender\ml-latest\genome-tags.csv")
    links         = pd.read_csv(r"C:\Users\Sumana\Desktop\mbti-movie-recommender\ml-latest\links.csv")
    mbti          = pd.read_csv(r"C:\Users\Sumana\Desktop\mbti-movie-recommender\MBTI 500.csv")

    print(f"  movies        : {len(movies):>9,} rows")
    print(f"  ratings       : {len(ratings):>9,} rows")
    print(f"  genome_scores : {len(genome_scores):>9,} rows")
    print(f"  mbti posts    : {len(mbti):>9,} rows")

    return movies, ratings, tags, genome_scores, genome_tags, links, mbti


# ============================================================
# STEP 2 — DATA CLEANING
# ============================================================

def clean_movies(movies: pd.DataFrame) -> pd.DataFrame:
    """Extract year, clean title, explode genres."""
    df = movies.copy()
    df["year"]        = df["title"].str.extract(r"\((\d{4})\)$").astype("Int64")
    df["title_clean"] = df["title"].str.replace(r"\s*\(\d{4}\)\s*$", "", regex=True).str.strip()
    df["genres_list"] = df["genres"].apply(
        lambda g: [] if g == "(no genres listed)" else g.split("|")
    )
    return df


def clean_ratings(ratings: pd.DataFrame, min_ratings_per_movie: int = 20) -> pd.DataFrame:
    """Drop NAs, filter cold-start movies, keep ratings in [0.5, 5]."""
    df = ratings.dropna().copy()
    df = df[(df["rating"] >= 0.5) & (df["rating"] <= 5.0)]
    counts = df.groupby("movieId").size()
    valid  = counts[counts >= min_ratings_per_movie].index
    df     = df[df["movieId"].isin(valid)].reset_index(drop=True)
    return df


def clean_mbti(mbti: pd.DataFrame) -> pd.DataFrame:
    """Lowercase, strip URLs, keep only letters + spaces."""
    df = mbti.copy()
    df["type"]  = df["type"].str.strip().str.upper()
    df["posts"] = (
        df["posts"]
        .str.lower()
        .apply(lambda x: re.sub(r"http\S+", " ", str(x)))
        .apply(lambda x: re.sub(r"[^a-z\s]", " ", x))
        .apply(lambda x: re.sub(r"\s+", " ", x).strip())
    )
    return df


def merge_genome(genome_scores: pd.DataFrame, genome_tags: pd.DataFrame) -> pd.DataFrame:
    """Join genome scores with human-readable tag names."""
    return genome_scores.merge(genome_tags, on="tagId")


def clean_data(movies, ratings, tags, genome_scores, genome_tags, mbti):
    movies  = clean_movies(movies)
    ratings = clean_ratings(ratings)
    mbti    = clean_mbti(mbti)
    genome  = merge_genome(genome_scores, genome_tags)
    return movies, ratings, genome, mbti


# ============================================================
# STEP 3 — MBTI PERSONALITY KNOWLEDGE BASE
# ============================================================
# These mappings encode research-based genre/tag preferences per
# MBTI type.  They are used as *priors*; the NLP layer (Step 6)
# derives data-driven query vectors from actual MBTI post corpora.

MBTI_GENRE_PREFS: dict[str, list[str]] = {
    "INTJ": ["Sci-Fi", "Thriller", "Mystery", "Drama"],
    "INTP": ["Sci-Fi", "Documentary", "Mystery", "Animation"],
    "ENTJ": ["Action", "Drama", "Thriller", "Biography"],
    "ENTP": ["Comedy", "Sci-Fi", "Adventure", "Mystery"],
    "INFJ": ["Drama", "Mystery", "Fantasy", "Romance"],
    "INFP": ["Fantasy", "Drama", "Animation", "Romance"],
    "ENFJ": ["Drama", "Romance", "Biography", "Musical"],
    "ENFP": ["Comedy", "Adventure", "Fantasy", "Romance"],
    "ISTJ": ["Crime", "Drama", "History", "Thriller"],
    "ISFJ": ["Drama", "Family", "Romance", "Comedy"],
    "ESTJ": ["Action", "Crime", "Drama", "Thriller"],
    "ESFJ": ["Comedy", "Romance", "Family", "Drama"],
    "ISTP": ["Action", "Thriller", "Crime", "Adventure"],
    "ISFP": ["Drama", "Romance", "Fantasy", "Animation"],
    "ESTP": ["Action", "Comedy", "Crime", "Adventure"],
    "ESFP": ["Comedy", "Musical", "Romance", "Adventure"],
}

MBTI_TAG_KEYWORDS: dict[str, list[str]] = {
    "INTJ": ["dystopia", "conspiracy", "complex", "thought-provoking", "dark", "philosophical"],
    "INTP": ["time travel", "science", "documentary", "space", "logic", "technology"],
    "ENTJ": ["leadership", "ambition", "power", "strategy", "war", "historical", "epic"],
    "ENTP": ["clever", "witty", "unconventional", "creative", "satire", "debate"],
    "INFJ": ["meaningful", "spiritual", "psychology", "empathy", "transformation"],
    "INFP": ["dream", "nature", "identity", "artistic", "emotional", "magic", "soul"],
    "ENFJ": ["inspiring", "charismatic", "social", "community", "friendship", "humanity"],
    "ENFP": ["creativity", "fun", "spontaneous", "relationships", "optimism", "quirky"],
    "ISTJ": ["law", "duty", "tradition", "procedural", "realistic", "crime"],
    "ISFJ": ["family", "caring", "nostalgic", "comfort", "heartwarming", "kindness"],
    "ESTJ": ["organization", "justice", "classic", "authority", "determination"],
    "ESFJ": ["social", "harmony", "family", "celebrations", "romance", "feel-good"],
    "ISTP": ["survival", "craft", "independent", "stoic", "suspense", "mechanics"],
    "ISFP": ["beauty", "gentle", "art", "nature", "sensitive", "aesthetics"],
    "ESTP": ["excitement", "risk", "competition", "energy", "live-action"],
    "ESFP": ["entertainment", "music", "performance", "joy", "social", "party"],
}


# ============================================================
# STEP 4 — MOVIE FEATURE MATRIX
# ============================================================

def build_movie_tag_matrix(genome: pd.DataFrame) -> pd.DataFrame:
    """
    Pivot genome-scores into a (movies × tags) relevance matrix.
    Normalise each column to [0, 1].
    """
    pivot = genome.pivot_table(
        index="movieId", columns="tag", values="relevance", fill_value=0
    )
    scaler = MinMaxScaler()
    normed = pd.DataFrame(
        scaler.fit_transform(pivot),
        index=pivot.index,
        columns=pivot.columns,
    )
    return normed


def build_genre_matrix(movies: pd.DataFrame) -> pd.DataFrame:
    """One-hot genre matrix indexed by movieId."""
    return movies.set_index("movieId")["genres"].str.get_dummies("|")


def build_combined_feature_matrix(
    tag_matrix: pd.DataFrame,
    genre_matrix: pd.DataFrame,
    tag_weight: float = 0.75,
    genre_weight: float = 0.25,
) -> pd.DataFrame:
    """
    Concatenate tag and genre features (weighted).
    Only movies present in both matrices are kept.
    """
    common = tag_matrix.index.intersection(genre_matrix.index)
    tag_sub   = tag_matrix.loc[common] * tag_weight
    genre_sub = genre_matrix.loc[common] * genre_weight
    # Align columns: tags and genres are disjoint, so simple concat works
    combined = pd.concat([tag_sub, genre_sub], axis=1)
    return combined


# ============================================================
# STEP 5 — COLLABORATIVE FILTERING  (SVD)
# ============================================================

def build_user_movie_matrix(
    ratings: pd.DataFrame,
    max_rows: int = 300_000,
    min_ratings_per_user: int = 20,
    max_movies: int = 3000
) -> pd.DataFrame:
    """
    Build sparse user × movie matrix safely.
    Limits users and movies to prevent memory errors.
    """

    # keep active users
    user_counts = ratings.groupby("userId").size()
    active_users = user_counts[user_counts >= min_ratings_per_user].index
    df = ratings[ratings["userId"].isin(active_users)].copy()

    # sample rows
    if len(df) > max_rows:
        df = df.sample(max_rows, random_state=42)

    # keep most-rated movies only
    movie_counts = df.groupby("movieId").size().sort_values(ascending=False)
    top_movies = movie_counts.head(max_movies).index
    df = df[df["movieId"].isin(top_movies)]

    print("  Users:", df["userId"].nunique())
    print("  Movies:", df["movieId"].nunique())
    print("  Ratings:", len(df))

    # pivot safely
    pivot = df.pivot_table(
        index="userId",
        columns="movieId",
        values="rating",
        fill_value=0
    )

    return pivot


def train_svd(
    user_movie_matrix: pd.DataFrame,
    n_components: int = 50,
    model_path: str = "svd_model.joblib",
) -> tuple:
    """
    Fit TruncatedSVD on the user-movie matrix.
    Returns (svd_model, user_factors, movie_factors, movie_ids).
    Saves the model to disk.
    """
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    user_factors  = svd.fit_transform(user_movie_matrix)             # (n_users, k)
    movie_factors = svd.components_.T                                # (n_movies, k)
    movie_ids     = list(user_movie_matrix.columns)

    joblib.dump({"svd": svd, "movie_ids": movie_ids,
                 "movie_factors": movie_factors}, model_path)
    print(f"  SVD model saved → {model_path}")
    print(f"  Explained variance ratio sum: {svd.explained_variance_ratio_.sum():.3f}")
    return svd, user_factors, movie_factors, movie_ids


# ============================================================
# STEP 6 — MBTI QUERY VECTOR
# ============================================================

def build_mbti_tfidf_profiles(mbti: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate all posts per MBTI type and compute a TF-IDF matrix.
    Returns a DataFrame (16 rows × vocab_size cols), indexed by type.
    """
    grouped = mbti.groupby("type")["posts"].apply(" ".join).reset_index()
    tfidf   = TfidfVectorizer(max_features=8000, stop_words="english", ngram_range=(1, 2))
    mat     = tfidf.fit_transform(grouped["posts"])
    df      = pd.DataFrame(
        mat.toarray(),
        index=grouped["type"],
        columns=tfidf.get_feature_names_out(),
    )
    return df, tfidf


def build_mbti_query_vector(
    mbti_type: str,
    feature_columns: list[str],
    tfidf_profile: pd.Series | None = None,
    boost_genre_weight: float = 0.5,
    boost_tag_weight: float = 1.0,
) -> np.ndarray:
    """
    Construct a query vector aligned with `feature_columns`
    (the combined movie feature matrix columns).

    Strategy
    --------
    1. Score each feature column using MBTI_TAG_KEYWORDS (keyword match).
    2. Score genre columns using MBTI_GENRE_PREFS.
    3. If a TF-IDF MBTI profile is available, add NLP-derived scores
       for tag columns that appear in the vocab.
    4. L2-normalise.
    """
    mbti_type = mbti_type.upper()
    vec       = np.zeros(len(feature_columns))
    col_lower = [c.lower() for c in feature_columns]

    tag_kws   = MBTI_TAG_KEYWORDS.get(mbti_type, [])
    genre_prf = MBTI_GENRE_PREFS.get(mbti_type, [])

    for i, col in enumerate(col_lower):
        # Tag keyword hits
        for kw in tag_kws:
            if kw in col:
                vec[i] += boost_tag_weight

        # Genre column hits
        for g in genre_prf:
            if g.lower() == col:          # exact genre column match
                vec[i] += boost_genre_weight

    # NLP-derived boost (optional, from TF-IDF profile)
    if tfidf_profile is not None:
        for i, col in enumerate(feature_columns):
            # Only apply to tag-like columns (not genre one-hots)
            words = col.lower().split()
            nlp_boost = sum(tfidf_profile.get(w, 0) for w in words)
            vec[i] += nlp_boost * 0.3

    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec


# ============================================================
# STEP 7 — RECOMMENDATION ENGINE
# ============================================================

def _avg_ratings(ratings: pd.DataFrame) -> pd.DataFrame:
    """Compute per-movie mean rating and rating count."""
    agg = ratings.groupby("movieId")["rating"].agg(["mean", "count"]).reset_index()
    agg.columns = ["movieId", "avg_rating", "n_ratings"]
    return agg


def recommend(
    mbti_type: str,
    feature_matrix: pd.DataFrame,
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    tfidf_profiles: pd.DataFrame | None = None,
    top_n: int = 10,
    min_avg_rating: float = 3.0,
    min_n_ratings: int = 50,
    content_weight: float = 0.55,
    rating_weight: float = 0.35,
    popularity_weight: float = 0.10,
) -> pd.DataFrame:
    """
    Hybrid recommendation:
        final_score = content_weight × cosine_sim
                    + rating_weight  × normalised_avg_rating
                    + popularity_weight × log_normalised_n_ratings

    Parameters
    ----------
    mbti_type       : one of the 16 MBTI types (case-insensitive)
    feature_matrix  : combined tag+genre matrix (movieId × features)
    movies          : cleaned movies DataFrame
    ratings         : cleaned ratings DataFrame
    tfidf_profiles  : optional (16 × vocab) DataFrame from build_mbti_tfidf_profiles
    top_n           : how many recommendations to return
    min_avg_rating  : exclude movies below this average rating
    min_n_ratings   : exclude movies with fewer ratings (quality filter)
    *_weight        : hybrid scoring weights (must sum to 1)

    Returns
    -------
    DataFrame with columns: movieId, title_clean, year, genres,
                             avg_rating, n_ratings, final_score
    """
    mbti_type = mbti_type.upper()
    assert mbti_type in MBTI_GENRE_PREFS, f"Unknown MBTI type: {mbti_type}"

    # --- Build query vector ---
    profile = tfidf_profiles.loc[mbti_type] if tfidf_profiles is not None else None
    query   = build_mbti_query_vector(
        mbti_type,
        feature_columns=list(feature_matrix.columns),
        tfidf_profile=profile,
    ).reshape(1, -1)

    # --- Cosine similarity ---
    sims = cosine_similarity(query, feature_matrix.values)[0]
    result = pd.DataFrame({"movieId": feature_matrix.index, "content_sim": sims})

    # --- Merge movie metadata ---
    meta_cols = ["movieId", "title_clean", "year", "genres", "genres_list"]
    result = result.merge(movies[meta_cols], on="movieId", how="left")

    # --- Genre affinity boost ---
    prefs = set(g.lower() for g in MBTI_GENRE_PREFS[mbti_type])
    result["genre_boost"] = result["genres_list"].apply(
        lambda lst: 1.15 if any(g.lower() in prefs for g in lst) else 1.0
    )
    result["content_sim"] = result["content_sim"] * result["genre_boost"]

    # --- Merge ratings ---
    avg = _avg_ratings(ratings)
    result = result.merge(avg, on="movieId", how="left")
    result["avg_rating"]  = result["avg_rating"].fillna(0)
    result["n_ratings"]   = result["n_ratings"].fillna(0)

    # --- Quality filter ---
    result = result[
        (result["avg_rating"]  >= min_avg_rating) &
        (result["n_ratings"]   >= min_n_ratings)
    ].copy()

    if result.empty:
        print("  Warning: no movies passed quality filters; relaxing thresholds.")
        result = pd.DataFrame({"movieId": feature_matrix.index, "content_sim": sims})
        result = result.merge(movies[meta_cols], on="movieId", how="left")
        result = result.merge(avg, on="movieId", how="left")
        result["avg_rating"] = result["avg_rating"].fillna(0)
        result["n_ratings"]  = result["n_ratings"].fillna(0)

    # --- Normalise signals ---
    max_sim     = result["content_sim"].max() or 1
    max_rating  = 5.0
    max_log_pop = np.log1p(result["n_ratings"].max() or 1)

    result["norm_content"]  = result["content_sim"]  / max_sim
    result["norm_rating"]   = result["avg_rating"]   / max_rating
    result["norm_pop"]      = np.log1p(result["n_ratings"]) / max_log_pop

    # --- Hybrid score ---
    result["final_score"] = (
        content_weight    * result["norm_content"] +
        rating_weight     * result["norm_rating"]  +
        popularity_weight * result["norm_pop"]
    )

    output_cols = ["movieId", "title_clean", "year", "genres",
                   "avg_rating", "n_ratings", "final_score"]
    return (
        result.sort_values("final_score", ascending=False)
              .head(top_n)[output_cols]
              .reset_index(drop=True)
    )


# ============================================================
# STEP 8 — EVALUATION
# ============================================================

def evaluate_coverage(feature_matrix: pd.DataFrame, movies: pd.DataFrame) -> float:
    """% of the full catalogue that can be recommended."""
    return len(set(feature_matrix.index) & set(movies["movieId"])) / len(movies) * 100


def evaluate_diversity(
    feature_matrix: pd.DataFrame,
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    tfidf_profiles: pd.DataFrame | None = None,
    top_n: int = 10,
) -> dict:
    """
    Per-MBTI type: count unique genres in the top-N recommendations.
    Returns a dict {mbti_type: n_unique_genres}.
    """
    results = {}
    for mtype in MBTI_GENRE_PREFS:
        recs = recommend(
            mtype, feature_matrix, movies, ratings,
            tfidf_profiles=tfidf_profiles, top_n=top_n,
            min_avg_rating=2.5, min_n_ratings=20,
        )
        if not recs.empty:
            all_genres = "|".join(recs["genres"].dropna())
            results[mtype] = len(set(all_genres.split("|")))
        else:
            results[mtype] = 0
    return results


def evaluate_rmse_svd(
    ratings: pd.DataFrame,
    n_components: int = 50,
    sample: int = 200_000,
) -> float:
    """
    Rough RMSE estimate for the SVD collaborative filter.
    Trains on 80 % and evaluates on 20 %.
    """
    df = ratings.sample(min(sample, len(ratings)), random_state=42)
    train, test = train_test_split(df, test_size=0.2, random_state=42)

    pivot = train.pivot_table(
        index="userId", columns="movieId", values="rating", fill_value=0
    )
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    U   = svd.fit_transform(pivot)
    V   = svd.components_           # (k, n_movies)

    user_idx  = {u: i for i, u in enumerate(pivot.index)}
    movie_idx = {m: i for i, m in enumerate(pivot.columns)}

    preds, actuals = [], []
    for _, row in test.iterrows():
        ui = user_idx.get(row["userId"])
        mi = movie_idx.get(row["movieId"])
        if ui is not None and mi is not None:
            pred = U[ui] @ V[:, mi]
            preds.append(np.clip(pred, 0.5, 5.0))
            actuals.append(row["rating"])

    rmse = np.sqrt(mean_squared_error(actuals, preds)) if preds else float("nan")
    return rmse


def run_evaluation(
    feature_matrix: pd.DataFrame,
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    tfidf_profiles: pd.DataFrame | None = None,
):
    """Print a full evaluation report."""
    print("\n" + "=" * 50)
    print("EVALUATION REPORT")
    print("=" * 50)

    cov = evaluate_coverage(feature_matrix, movies)
    print(f"Catalogue coverage     : {cov:.1f} %")

    diversity = evaluate_diversity(feature_matrix, movies, ratings, tfidf_profiles)
    avg_div   = np.mean(list(diversity.values()))
    print(f"Avg genre diversity    : {avg_div:.1f} unique genres per MBTI")

    print("Computing SVD RMSE (sample) …", end=" ", flush=True)
    rmse = evaluate_rmse_svd(ratings)
    print(f"{rmse:.4f}")

    print("\nPer-type genre diversity:")
    for mtype, n in sorted(diversity.items()):
        bar = "█" * n
        print(f"  {mtype:6s}  {bar}  ({n})")

    return {"coverage": cov, "avg_diversity": avg_div, "svd_rmse": rmse}


# ============================================================
# STEP 9 — DEMO / MAIN RUNNER
# ============================================================

def demo_recommendations(
    feature_matrix: pd.DataFrame,
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    tfidf_profiles: pd.DataFrame | None = None,
    types_to_demo: list[str] | None = None,
    top_n: int = 5,
):
    if types_to_demo is None:
        types_to_demo = ["INTJ", "ENFP", "ISTP", "ESFJ"]

    for mtype in types_to_demo:
        recs = recommend(
            mtype, feature_matrix, movies, ratings,
            tfidf_profiles=tfidf_profiles, top_n=top_n,
        )
        print(f"\n{'─'*55}")
        print(f"  Top {top_n} movies for  {mtype}")
        genres_pref = ", ".join(MBTI_GENRE_PREFS[mtype])
        print(f"  Genre prefs: {genres_pref}")
        print(f"{'─'*55}")
        for rank, (_, row) in enumerate(recs.iterrows(), 1):
            title  = str(row["title_clean"])[:36].ljust(37)
            year   = str(row.get("year", "")).ljust(5)
            rating = f"{row['avg_rating']:.2f}★"
            score  = f"{row['final_score']:.4f}"
            print(f"  {rank}. {title} {year}  {rating}  score={score}")


def main():
    print("=" * 55)
    print("  MBTI Movie Recommendation System — Pipeline Run")
    print("=" * 55)

    # ── 1. Load ───────────────────────────────────────────────
    print("\n[1/8] Loading data …")
    movies, ratings, tags, genome_scores, genome_tags, links, mbti = load_data()

    # ── 2. Clean ──────────────────────────────────────────────
    print("\n[2/8] Cleaning data …")
    movies, ratings, genome, mbti = clean_data(
        movies, ratings, tags, genome_scores, genome_tags, mbti
    )
    print(f"  Clean movies : {len(movies):,}  |  Clean ratings : {len(ratings):,}")

    # ── 3. Feature matrices ───────────────────────────────────
    print("\n[3/8] Building movie feature matrices …")
    tag_matrix   = build_movie_tag_matrix(genome)
    genre_matrix = build_genre_matrix(movies)
    feat_matrix  = build_combined_feature_matrix(tag_matrix, genre_matrix)
    print(f"  Combined feature matrix : {feat_matrix.shape}")

    # ── 4. SVD collaborative filter ───────────────────────────
    print("\n[4/8] Training SVD collaborative filter …")
    um_matrix = build_user_movie_matrix(ratings)
    svd, U, V, mids = train_svd(um_matrix)

    # ── 5. MBTI TF-IDF profiles ───────────────────────────────
    print("\n[5/8] Computing MBTI TF-IDF profiles from posts …")
    tfidf_profiles, tfidf_model = build_mbti_tfidf_profiles(mbti)
    print(f"  Vocabulary size : {len(tfidf_model.get_feature_names_out()):,}")
    print(f"  MBTI types seen : {sorted(tfidf_profiles.index.tolist())}")

    # ── 6. Demo recommendations ───────────────────────────────
    print("\n[6/8] Demo recommendations …")
    demo_recommendations(
        feat_matrix, movies, ratings,
        tfidf_profiles=tfidf_profiles,
        types_to_demo=["INTJ", "ENFP", "ISTP", "ESFJ"],
    )

    # ── 7. Evaluation ─────────────────────────────────────────
    print("\n[7/8] Running evaluation …")
    metrics = run_evaluation(feat_matrix, movies, ratings, tfidf_profiles)

    # ── 8. Save artefacts for the web app ─────────────────────
    print("\n[8/8] Saving artefacts …")
    feat_matrix.to_parquet("feature_matrix.parquet")
    tfidf_profiles.to_parquet("tfidf_profiles.parquet")
    movies.to_parquet("movies_clean.parquet")
    print("  Saved: feature_matrix.parquet, tfidf_profiles.parquet, movies_clean.parquet")
    print("  Run the web app with:  streamlit run app.py")
    print("\n✅  Pipeline complete.\n")


if __name__ == "__main__":
    main()


# In[ ]:




