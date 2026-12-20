"""FastAPI service: recommendations from the latent-factor model."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from recsys.data import load_movies, load_ratings
from recsys.models import ItemItemCF, SVDRecommender

app = FastAPI(title="MovieLens recommender", version="0.1.0",
              description="SVD recommender trained on the public MovieLens small dataset.")

RATINGS = load_ratings()
MOVIES = load_movies()
MODEL = SVDRecommender(components=32).fit(RATINGS)
SIMILARITY = ItemItemCF(neighbours=50).fit(RATINGS)
TITLES = MOVIES.set_index("movieId")["title"].to_dict()
GENRES = MOVIES.set_index("movieId")["genres"].to_dict()
SEEN = RATINGS.groupby("userId")["movieId"].apply(set).to_dict()


class Recommendation(BaseModel):
    movieId: int
    title: str
    genres: str
    score: float


class Similar(BaseModel):
    movieId: int
    title: str
    similarity: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "users": int(RATINGS["userId"].nunique()),
            "movies_rated": int(RATINGS["movieId"].nunique()),
            "model": "svd-32"}


@app.get("/recommend/{user_id}", response_model=list[Recommendation])
def recommend(user_id: int, k: int = 10) -> list[Recommendation]:
    if user_id not in SEEN:
        raise HTTPException(status_code=404, detail=f"unknown user {user_id}")
    scores = MODEL.score_items(user_id, RATINGS)
    order = np.argsort(-scores)
    picks = [int(MODEL.items_[i]) for i in order if int(MODEL.items_[i]) not in SEEN[user_id]][:k]
    return [Recommendation(movieId=m, title=TITLES.get(m, str(m)),
                           genres=GENRES.get(m, ""), score=round(float(scores[i]), 4))
            for m, i in ((m, MODEL.item_index_[m]) for m in picks)]


@app.get("/similar/{movie_id}", response_model=list[Similar])
def similar(movie_id: int, k: int = 6) -> list[Similar]:
    if movie_id not in SIMILARITY.item_index_:
        raise HTTPException(status_code=404, detail=f"unknown movie {movie_id}")
    row = SIMILARITY.similarity_[SIMILARITY.item_index_[movie_id]].toarray().ravel()
    order = np.argsort(-row)[:k]
    return [Similar(movieId=int(SIMILARITY.items_[i]),
                    title=TITLES.get(int(SIMILARITY.items_[i]), str(int(SIMILARITY.items_[i]))),
                    similarity=round(float(row[i]), 4))
            for i in order if row[i] > 0]
