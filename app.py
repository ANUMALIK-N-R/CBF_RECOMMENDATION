# app.py
import os
import io
import requests
import zipfile
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, avg, sqrt, sum as _sum, abs as _abs, lit, when
from pyspark.sql import functions as F

# --- Streamlit page config ---
st.set_page_config(layout="wide", page_title="Movie Recommender", page_icon="🎬")

# --- Spark Session Initialization ---
@st.cache_resource
def init_spark():
    return (SparkSession.builder
            .appName("Streamlit-UserBasedCF")
            .config("spark.driver.memory", "4g")
            .config("spark.sql.adaptive.enabled", "true")
            .getOrCreate())

spark = init_spark()

# --- Ensure Data Exists ---
def ensure_data():
    base_path = os.path.abspath("Movie-recommendation-system")
    movies_path = os.path.join(base_path, "movies.csv")
    ratings_path = os.path.join(base_path, "ratings.csv")

    if os.path.exists(movies_path) and os.path.exists(ratings_path):
        return base_path

    st.info("Downloading MovieLens dataset...")
    os.makedirs(base_path, exist_ok=True)
    url = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"

    try:
        response = requests.get(url)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
            for filename in ["movies.csv", "ratings.csv"]:
                z.extract(f"ml-latest-small/{filename}", path=base_path)
                os.rename(
                    os.path.join(base_path, f"ml-latest-small/{filename}"),
                    os.path.join(base_path, filename)
                )
        st.success("Dataset downloaded successfully!")
    except Exception as e:
        st.error(f"Error downloading dataset: {e}")
        st.stop()
    return base_path

# --- Data Loading ---
@st.cache_data
def load_data():
    base_path = ensure_data()
    movies_path = os.path.join(base_path, "movies.csv")
    ratings_path = os.path.join(base_path, "ratings.csv")

    movies_df = spark.read.csv(movies_path, header=True, inferSchema=True)
    ratings_df = spark.read.csv(ratings_path, header=True, inferSchema=True)

    combined_df = ratings_df.join(movies_df, on="movieId", how="inner") \
                            .select("userId", "movieId", "title", "genres", "rating") \
                            .dropDuplicates(["userId", "movieId"]) \
                            .drop("title", "genres")

    user_avg_df = combined_df.groupBy("userId").agg(avg("rating").alias("user_avg"))
    ratings_with_avg = combined_df.join(user_avg_df, on="userId")

    # Compute user similarity (Pearson)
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
    ).withColumn("similarity", col("num") / (col("den1") * col("den2"))) \
     .fillna(0, subset=["similarity"]) \
     .persist()

    # Trigger small action
    user_similarity.limit(1).collect()

    return movies_df, combined_df, user_avg_df, user_similarity

movies_df, combined_df, user_avg_df, user_similarity = load_data()

# --- Recommendation Function ---
def recommend_movies(combined_df, user_avg_df, user_similarity, movies_df, target_user, liked_movie, top_n=5):
    liked_movies = movies_df.filter(col("title").like(f"%{liked_movie}%"))
    if liked_movies.count() == 0:
        st.error(f"Movie '{liked_movie}' not found.")
        return None, None

    # Dropdown if multiple matches
    if liked_movies.count() > 1:
        options = [row['title'] for row in liked_movies.collect()]
        selected_title = st.selectbox("Multiple movies found. Select one:", options)
        liked_movie_row = liked_movies.filter(col("title") == selected_title).first()
    else:
        liked_movie_row = liked_movies.first()
        selected_title = liked_movie_row['title']

    liked_movie_id = liked_movie_row['movieId']

    # Target user average
    target_avg_row = user_avg_df.filter(col("userId") == target_user).first()
    if not target_avg_row:
        st.error(f"User {target_user} not found.")
        return None, None
    target_avg = target_avg_row['user_avg']

    # Already rated movies
    rated_movies = combined_df.filter(col("userId") == target_user).select("movieId").distinct()

    # Users who liked the reference movie
    users_who_liked = combined_df.filter((col("movieId") == liked_movie_id) & (col("rating") >= 4.0)) \
                                 .select("userId", "rating")
    
    # Similarity with target user
    sim1 = user_similarity.filter(col("user1") == target_user).join(
        users_who_liked, user_similarity.user2 == users_who_liked.userId
    ).select(col("user2").alias("other_user"), col("similarity"), col("rating").alias("their_rating"))

    sim2 = user_similarity.filter(col("user2") == target_user).join(
        users_who_liked, user_similarity.user1 == users_who_liked.userId
    ).select(col("user1").alias("other_user"), col("similarity"), col("rating").alias("their_rating"))

    similar_users = sim1.union(sim2).filter(col("similarity") > 0.1)
    if similar_users.count() == 0:
        st.warning("No similar users found.")
        return None, selected_title

    # Candidate movies
    unrated_movies = combined_df.select("movieId").distinct().subtract(rated_movies)
    ratings_with_avg = combined_df.join(user_avg_df, "userId")
    
    pred_data = similar_users.join(
        ratings_with_avg.select("userId", "movieId", "rating", "user_avg"),
        similar_users.other_user == ratings_with_avg.userId
    ).join(unrated_movies, "movieId")

    pred_data = pred_data.withColumn("weighted_dev", col("similarity") * (col("rating") - col("user_avg"))) \
                         .withColumn("abs_sim", _abs(col("similarity")))

    predictions = pred_data.groupBy("movieId").agg(
        _sum("weighted_dev").alias("sum_weighted_dev"),
        _sum("abs_sim").alias("sum_abs_sim"),
        col("movieId")
    ).withColumn("den", when(col("sum_abs_sim")==0, lit(1e-6)).otherwise(col("sum_abs_sim"))) \
     .withColumn("predicted_rating", lit(target_avg) + (col("sum_weighted_dev") / col("den")))

    predictions = predictions.join(movies_df, "movieId") \
                             .orderBy(col("predicted_rating").desc()) \
                             .limit(top_n)
    
    return predictions, selected_title

# --- Plotting ---
def plot_recommendations(pred_df, liked_movie_title, target_user):
    df = pred_df.toPandas()
    fig, ax = plt.subplots(figsize=(10,6))
    colors = plt.cm.viridis(np.linspace(0.3,0.9,len(df)))
    ax.barh(df['title'], df['predicted_rating'], color=colors)
    ax.set_xlabel("Predicted Rating")
    ax.set_title(f"Top Recommendations for User {target_user}\nBased on '{liked_movie_title}'")
    ax.invert_yaxis()
    return fig

# --- Streamlit UI ---
st.title("🎬 User-Based Movie Recommender")

st.sidebar.header("Get Recommendations")
max_user_id = user_avg_df.select(F.max("userId")).first()[0]
target_user = st.sidebar.number_input("Enter User ID", min_value=1, max_value=max_user_id, value=10)
liked_movie = st.sidebar.text_input("Enter a Movie You Liked", value="Pulp Fiction (1994)")
top_n = st.sidebar.slider("Number of Recommendations", 3, 20, 5)

if st.sidebar.button("Generate Recommendations"):
    with st.spinner("Generating recommendations..."):
        recommendations, selected_title = recommend_movies(
            combined_df, user_avg_df, user_similarity, movies_df,
            target_user, liked_movie, top_n
        )
        if recommendations is not None:
            st.subheader(f"Top {top_n} Recommendations based on '{selected_title}'")
            st.dataframe(recommendations.toPandas().style.format({'predicted_rating': '{:.2f}'}))

            fig = plot_recommendations(recommendations, selected_title, target_user)
            st.pyplot(fig)
        else:
            st.info("No recommendations found. Try another movie or user.")
