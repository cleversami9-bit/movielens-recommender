"""Load MovieLens and split it the way the evaluation protocol says."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "data"


def load_ratings(directory: str | Path = DEFAULT_DIR) -> pd.DataFrame:
    path = Path(directory) / "ratings.csv"
    frame = pd.read_csv(path, dtype={"userId": int, "movieId": int,
                                     "rating": float, "timestamp": int})
    if frame.empty:
        raise ValueError(f"no ratings in {path}")
    return frame


def load_movies(directory: str | Path = DEFAULT_DIR) -> pd.DataFrame:
    frame = pd.read_csv(Path(directory) / "movies.csv", dtype={"movieId": int})
    return frame


def leave_last_out(ratings: pd.DataFrame, holdout: int = 10,
                   min_ratings: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out each user's most recent ``holdout`` ratings, by timestamp.

    Users with fewer than ``min_ratings`` ratings are dropped entirely: with 5
    ratings there is nothing left to learn from after a holdout.
    """
    ordered = ratings.sort_values(["userId", "timestamp", "movieId"])
    counts = ordered.groupby("userId").size()
    keep = counts[counts >= min_ratings].index
    ordered = ordered[ordered["userId"].isin(keep)]
    test = ordered.groupby("userId").tail(holdout)
    train = ordered.drop(test.index)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def summary(ratings: pd.DataFrame, movies: pd.DataFrame) -> dict:
    return {
        "ratings": int(len(ratings)),
        "users": int(ratings["userId"].nunique()),
        "movies_rated": int(ratings["movieId"].nunique()),
        "movies_in_catalogue": int(len(movies)),
        "mean_rating": round(float(ratings["rating"].mean()), 3),
        "sparsity": round(1 - len(ratings) /
                          (ratings["userId"].nunique() * ratings["movieId"].nunique()), 4),
    }
