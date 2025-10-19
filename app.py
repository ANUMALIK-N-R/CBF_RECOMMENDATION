# app.py
import streamlit as st
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, count, avg, stddev, explode, array, lit, sqrt, sum as _sum, when, abs as _abs
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.linalg import Vectors, DenseVector
import numpy as np
import pandas as pd
from itertools import combinations
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set page config
st.set_page_config(layout="wide", page_title="Movie Recommender", page_icon="🎬")

# --- Spark Session Initialization (Cached) ---

@st.cache_resource
def init_spark():
    """
    Initializes and returns a SparkSession.
    """
    return (SparkSession.builder
            .appName("Streamlit-UserBasedCF")
            .config("spark.driver.memory", "4g")
            .config("spark.sql.adaptive.enabled", "true")
            .getOrCreate())

# --- Data Loading & Preprocessing (Cached) ---

@st.cache_data
def load_and_preprocess_data(_spark: SparkSession):
    """
    Loads data and computes all-pairs user similarity.
    This function is cached to run only once.
    """
    
    # Define paths
    base_path = "Movie-recommendation-system"
    movies_path = os.path.join(base_path, "movies.csv")
    ratings_path = os.path.join(base_path, "ratings.csv")

    if not os.path.exists(base_path):
        st.error(f"Data directory '{base_path}' not found.")
        st.error("Please clone the repo first: git clone https://github.com/sankalpjain99/Movie-recommendation-system.git")
        return None, None, None, None

    # Load data
    movies_df = _spark.read.csv(movies_path, header=True, inferSchema=True)
    ratings_df = _spark.read.csv(ratings_path, header=True, inferSchema=True)

    # Preprocessing (as in your script)
    combined_df = ratings_df.join(movies_df, on="movieId", how="inner")
    combined_df = combined_df.select("userId", "movieId", "title", "genres", "rating")
    combined_df = combined_df.dropDuplicates(["userId", "movieId"])
    combined_df = combined_df.drop("title", "genres")

    # Calculate user average ratings
    user_avg_df = combined_df.groupBy("userId").agg(avg("rating").alias("user_avg"))
    ratings_with_avg = combined_df.join(user_avg_df, on="userId")

    # --- Similarity Calculation (Pearson) ---
    user_pairs = ratings_with_avg.alias("r1").join(
        ratings_with_avg.alias("r2"),
        (col("r1.movieId") == col("r2.movieId")) & (col("r1.userId") < col("r2.userId"))
    ).select(
        col("r1.userId").alias("user1"),
        col("r2.userId").alias("user2"),
        (col("r1.rating") - col("r1.user_avg")).alias("r1_diff"),
        (col("r2.rating") - col("r2.user_avg")).alias("r2_diff")
    )

    user_similarity = user_pairs.groupBy("user1", "user2").agg(
        _sum(col("r1_diff") * col("r2_diff")).alias("num"),
        sqrt(_sum(col("r1_diff") ** 2)).alias("den1"),
        sqrt(_sum(col("r2_diff") ** 2)).alias("den2")
    ).withColumn("similarity", col("num") / (col("den1") * col("den2")))

    # Handle nulls (from 0/0 division or single co-rated item)
    user_similarity = user_similarity.fillna(0, subset=["similarity"])

    # Persist the most critical DataFrame
    user_similarity.persist()
    user_similarity.count() # Force execution

    return movies_df, combined_df, user_avg_df, user_similarity

# --- Recommendation Function (Modified) ---

def recommend_based_on_liked_movie(combined_df: DataFrame, user_avg_df: DataFrame, 
                                     user_similarity: DataFrame, movies_df: DataFrame,
                                     TARGET_USER: int, LIKED_MOVIE: str, TOP_N: int = 5):
    """
    Generate top-N recommendations.
    Modified to use st.warning/st.error and return the found movie title.
    """
    
    # Find the movie ID for the liked movie
    liked_movie_info = movies_df.filter(col("title").like(f"%{LIKED_MOVIE}%"))
    
    if liked_movie_info.count() == 0:
        st.error(f"Movie '{LIKED_MOVIE}' not found.")
        # Try to find similar titles
        similar_titles = movies_df.filter(col("title").like(f"%{LIKED_MOVIE.split()[0]}%"))
        if similar_titles.count() > 0:
            st.warning("Did you mean one of these?")
            st.dataframe(similar_titles.select("title").limit(10))
        return None, None, None
    
    # Handle multiple matches
    if liked_movie_info.count() > 1:
        st.warning(f"Multiple movies match '{LIKED_MOVIE}'. Using the first one:")
        st.dataframe(liked_movie_info.select("title").limit(10))
        
    liked_movie_first = liked_movie_info.first()
    LIKED_MOVIE_ID = liked_movie_first["movieId"]
    LIKED_MOVIE_TITLE = liked_movie_first["title"]
    
    # Get target user average rating
    target_user_avg_row = user_avg_df.filter(col("userId") == TARGET_USER).select("user_avg").first()
    if target_user_avg_row is None:
        st.error(f"User {TARGET_USER} not found. Cannot generate recommendations.")
        return None, None, None
    target_user_avg = target_user_avg_row[0]
    
    # Movies already rated by target user
    rated_movies = combined_df.filter(col("userId") == TARGET_USER).select("movieId").distinct()
    
    # Step 1: Find users who liked the reference movie (rating >= 4)
    users_who_liked = combined_df.filter(
        (col("movieId") == LIKED_MOVIE_ID) & (col("rating") >= 4.0)
    ).select("userId", "rating")
    
    # Step 2: Compute similarities with target user
    sim_user1 = user_similarity.filter(col("user1") == TARGET_USER).join(
        users_who_liked, user_similarity.user2 == users_who_liked.userId
    ).select(col("user2").alias("other_user"), col("similarity"), col("rating").alias("their_rating_on_liked_movie"))
    
    sim_user2 = user_similarity.filter(col("user2") == TARGET_USER).join(
        users_who_liked, user_similarity.user1 == users_who_liked.userId
    ).select(col("user1").alias("other_user"), col("similarity"), col("rating").alias("their_rating_on_liked_movie"))
    
    similar_users = sim_user1.union(sim_user2).filter(col("similarity") > 0.1) # Added a small threshold
    
    if similar_users.count() == 0:
        st.warning(f"No sufficiently similar users found who also liked '{LIKED_MOVIE_TITLE}'.")
        return None, None, LIKED_MOVIE_TITLE
    
    # Step 3: Candidate movies (unrated by target user)
    unrated_movies = combined_df.select("movieId").distinct().subtract(rated_movies)
    
    # Step 4: Prepare prediction data
    ratings_with_avg = combined_df.join(user_avg_df, "userId")
    
    prediction_data = similar_users.join(
        ratings_with_avg.select("userId", "movieId", "rating", "user_avg"),
        similar_users.other_user == ratings_with_avg.userId
    ).join(unrated_movies, "movieId")
    
    prediction_data = prediction_data.withColumn(
        "weighted_deviation", col("similarity") * (col("rating") - col("user_avg"))
    ).withColumn(
        "abs_similarity", _abs(col("similarity"))
    )
    
    # Step 5: Aggregate predictions
    predictions = prediction_data.groupBy("movieId").agg(
        _sum("weighted_deviation").alias("sum_weighted_dev"),
        _sum("abs_similarity").alias("sum_abs_sim"),
        count("*").alias("num_neighbors"),
        avg("rating").alias("avg_rating_by_neighbors")
    ).withColumn(
        "denominator", 
        when(col("sum_abs_sim") == 0, lit(1e-6)).otherwise(col("sum_abs_sim")) # Avoid division by zero
    ).withColumn(
        "predicted_rating", lit(target_user_avg) + (col("sum_weighted_dev") / col("denominator"))
    ).filter(col("num_neighbors") >= 2) # Require at least 2 neighbors
    
    # Clip ratings to 0.5–5.0
    predictions = predictions.withColumn(
        "predicted_rating",
        when(col("predicted_rating") > 5.0, 5.0)
        .when(col("predicted_rating") < 0.5, 0.5)
        .otherwise(col("predicted_rating"))
    )
    
    # Step 6: Join movie info and get Top-N
    recommendations = predictions.join(movies_df, "movieId")
    top_n = recommendations.select(
        "movieId", "title", "genres", "predicted_rating", "num_neighbors", "avg_rating_by_neighbors"
    ).orderBy(col("predicted_rating").desc()).limit(TOP_N)
    
    if top_n.count() == 0:
        st.warning("Could not find any new recommendations based on the criteria.")
        return None, None, LIKED_MOVIE_TITLE
        
    return top_n, prediction_data, LIKED_MOVIE_TITLE

# --- Plotting Functions (Modified) ---

def plot_predicted_ratings(top_n_df, LIKED_MOVIE_TITLE, TARGET_USER):
    top_n_pd = top_n_df.toPandas()
    fig = plt.figure(figsize=(12,6))
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_n_pd)))
    plt.barh(range(len(top_n_pd)), top_n_pd['predicted_rating'], color=colors)
    plt.yticks(range(len(top_n_pd)), top_n_pd['title'])
    plt.xlabel("Predicted Rating", fontsize=12, fontweight='bold')
    plt.title(f"Top {len(top_n_pd)} Recommendations for User {TARGET_USER}\nBased on '{LIKED_MOVIE_TITLE}'", fontsize=14, fontweight='bold')
    plt.xlim(0,5.5)
    plt.gca().invert_yaxis()
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    return fig # Return the figure

def plot_predicted_vs_neighbors(top_n_df, LIKED_MOVIE_TITLE, TARGET_USER):
    top_n_pd = top_n_df.toPandas()
    fig, ax = plt.subplots(figsize=(12,7)) # Increased height
    x = np.arange(len(top_n_pd))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, top_n_pd['predicted_rating'], width, label='Predicted Rating', color='steelblue', alpha=0.8)
    bars2 = ax.bar(x + width/2, top_n_pd['avg_rating_by_neighbors'], width, label='Avg Rating by Similar Users', color='coral', alpha=0.8)
    
    ax.set_ylabel('Rating', fontsize=12, fontweight='bold')
    ax.set_title(f'Predicted vs Avg Rating by Similar Users\n(Target user {TARGET_USER}, liked "{LIKED_MOVIE_TITLE}")', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f"{row[:25]}..." for row in top_n_pd['title']], rotation=45, ha='right', fontsize=10)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0,5.5)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}', ha='center', va='bottom', fontsize=9)
    plt.tight_layout()
    return fig # Return the figure

def plot_contributors(top_n_df, LIKED_MOVIE_TITLE, TARGET_USER):
    top_n_pd = top_n_df.toPandas()
    fig = plt.figure(figsize=(10,6))
    plt.scatter(top_n_pd['num_neighbors'], top_n_pd['predicted_rating'], 
                s=300, alpha=0.6, c=range(len(top_n_pd)), cmap='coolwarm', edgecolors='black', linewidth=2)
    
    for i, row in top_n_pd.iterrows():
        plt.annotate(row['title'][:35], 
                     (row['num_neighbors'], row['predicted_rating']),
                     fontsize=9, ha='left', va='bottom', xytext=(5,5), textcoords='offset points')
    
    plt.xlabel('Number of Contributing Similar Users', fontsize=12, fontweight='bold')
    plt.ylabel('Predicted Rating', fontsize=12, fontweight='bold')
    plt.title(f'Recommendation Confidence\n(Target user {TARGET_USER}, liked "{LIKED_MOVIE_TITLE}")', fontsize=13, fontweight='bold')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    return fig # Return the figure

# --- Streamlit App UI ---

st.title("🎬 User-Based Movie Recommender")

# Initialize Spark
spark = init_spark()

# Load and preprocess data
with st.spinner("Initializing recommender... (This may take a minute on first run)"):
    data_load_state = st.empty()
    data = load_and_preprocess_data(spark)
    if data[0] is None:
        st.stop()
    movies_df, combined_df, user_avg_df, user_similarity = data
    data_load_state.success("Recommender is ready!")

# --- User Inputs ---
st.sidebar.header("Get Recommendations")

# Get max user ID
try:
    max_user_id = user_avg_df.select(F.max("userId")).first()[0]
except Exception as e:
    max_user_id = 610 # Fallback from your script's data

target_user = st.sidebar.number_input(
    f"Enter Your User ID (1-{max_user_id})", 
    min_value=1, 
    max_value=max_user_id, 
    value=10
)

liked_movie = st.sidebar.text_input(
    "Enter a Movie You Liked", 
    value="Pulp Fiction (1994)"
)

top_n_count = st.sidebar.slider(
    "Number of Recommendations", 
    min_value=3, 
    max_value=20, 
    value=5
)

if st.sidebar.button("Generate Recommendations", type="primary"):
    with st.spinner(f"Finding recommendations for User {target_user} based on '{liked_movie}'..."):
        top_n, prediction_data, found_title = recommend_based_on_liked_movie(
            combined_df=combined_df,
            user_avg_df=user_avg_df,
            user_similarity=user_similarity,
            movies_df=movies_df,
            TARGET_USER=target_user,
            LIKED_MOVIE=liked_movie,
            TOP_N=top_n_count
        )

    if top_n is not None:
        st.header(f"Top {top_n_count} Recommendations")
        st.dataframe(top_n.toPandas().style.format({'predicted_rating': '{:.2f}', 'avg_rating_by_neighbors': '{:.2f}'}))
        
        st.header("Analysis of Recommendations")
        
        # Plot 1
        fig1 = plot_predicted_ratings(top_n, found_title, target_user)
        st.pyplot(fig1)
        
        # Plot 2 & 3 in columns
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Predicted vs. Neighbor's Avg")
            fig2 = plot_predicted_vs_neighbors(top_n, found_title, target_user)
            st.pyplot(fig2)
        
        with col2:
            st.subheader("Confidence (by # of Neighbors)")
            fig3 = plot_contributors(top_n, found_title, target_user)
            st.pyplot(fig3)
    else:
        st.info("No recommendations to display. Try a different movie or user.")
else:
    st.info("Enter a user ID and a movie in the sidebar to get started.")
