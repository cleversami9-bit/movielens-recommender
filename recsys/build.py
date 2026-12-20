"""Train the shipping model, export the demo payload and the metrics report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import leave_last_out, load_movies, load_ratings, summary
from .evaluate import evaluate_all
from .models import ItemItemCF, PopularityRecommender, SVDRecommender


def top_titles(movies: pd.DataFrame, movie_ids, k: int) -> list[dict]:
    lookup = movies.set_index("movieId")["title"].to_dict()
    genres = movies.set_index("movieId")["genres"].to_dict()
    return [{"movieId": int(m), "title": lookup.get(int(m), f"movie {m}"),
             "genres": genres.get(int(m), "")} for m in list(movie_ids)[:k]]


def recommend_for(model, train: pd.DataFrame, user_id: int, movies: pd.DataFrame,
                  k: int = 10) -> list[dict]:
    seen = set(train.loc[train["userId"] == user_id, "movieId"])
    scores = model.score_items(user_id, train)
    order = np.argsort(-scores)
    picks = [int(model.items_[i]) for i in order if int(model.items_[i]) not in seen][:k]
    return top_titles(movies, picks, k)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Train, evaluate and export the recommender.")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--demo-users", type=int, default=40)
    p.add_argument("--similar-to", type=int, default=6)
    p.add_argument("--report-out", default="reports/metrics.json")
    p.add_argument("--demo-out", default="docs/demo.json")
    p.add_argument("--model-out", default="models/recommender.joblib")
    args = p.parse_args(argv)

    ratings = load_ratings()
    movies = load_movies()
    train, test = leave_last_out(ratings)
    dataset = summary(ratings, movies)
    dataset.update({"train_ratings": int(len(train)), "test_ratings": int(len(test)),
                    "users_evaluated": int(test["userId"].nunique())})

    report = evaluate_all(
        [PopularityRecommender(), ItemItemCF(neighbours=100), SVDRecommender(components=32)],
        train, test, k=args.k, catalogue=len(movies))
    report["dataset"] = dataset

    Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_out).write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Shipping model: fit on everything, including the held-out rows.
    best = max(report["results"], key=lambda row: row[f"ndcg@{args.k}"])["model"]
    builders = {"popularity": PopularityRecommender,
                "item_item_cf": lambda: ItemItemCF(neighbours=100),
                "svd": lambda: SVDRecommender(components=32)}
    model = builders[best]().fit(ratings)
    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "name": best}, args.model_out)

    # Demo payload: real users, their real history, real recommendations.
    history = ratings.sort_values(["userId", "timestamp"]).groupby("userId")["movieId"].apply(list)
    users = sorted(ratings["userId"].unique())[: args.demo_users]
    demo = {
        "dataset": dataset,
        "metrics": report["results"],
        "k": args.k,
        "shipping_model": best,
        "users": [],
    }
    for user in users:
        watched = history[user][-12:]
        demo["users"].append({
            "userId": int(user),
            "recently_rated": top_titles(movies, watched, 12),
            "recommendations": recommend_for(model, ratings, user, movies, args.k),
        })

    similarity = ItemItemCF(neighbours=50).fit(ratings)
    lookup = movies.set_index("movieId")
    popular = ratings.groupby("movieId").size().sort_values(ascending=False).head(12).index
    demo["similar"] = []
    for movie in popular:
        index = similarity.item_index_[int(movie)]
        row = similarity.similarity_[index].toarray().ravel()
        neighbours = np.argsort(-row)[: args.similar_to]
        demo["similar"].append({
            "movie": {"movieId": int(movie), "title": str(lookup.loc[movie, "title"])},
            "also_liked": [{"movieId": int(similarity.items_[i]),
                            "title": str(lookup.loc[int(similarity.items_[i]), "title"])}
                           for i in neighbours if row[i] > 0],
        })

    Path(args.demo_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.demo_out).write_text(json.dumps(demo, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    print(json.dumps({"dataset": dataset, "results": report["results"],
                      "shipping_model": best}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
