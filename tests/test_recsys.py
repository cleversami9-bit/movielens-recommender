import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from recsys.data import leave_last_out, load_movies, load_ratings, summary
from recsys.evaluate import evaluate_model
from recsys.metrics import (average_precision_at_k, ndcg_at_k, precision_at_k,
                            recall_at_k)
from recsys.models import ItemItemCF, PopularityRecommender, SVDRecommender

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ratings():
    return load_ratings()


@pytest.fixture(scope="module")
def movies():
    return load_movies()


@pytest.fixture(scope="module")
def split(ratings):
    return leave_last_out(ratings)


def test_dataset_shape(ratings, movies):
    info = summary(ratings, movies)
    assert info["ratings"] == 100836
    assert info["users"] == 610
    assert info["movies_rated"] == 9724
    assert info["movies_in_catalogue"] == 9742
    assert 3.4 < info["mean_rating"] < 3.6


def test_leave_last_out_holds_ten_per_user(split, ratings):
    train, test = split
    counts = test.groupby("userId").size()
    assert set(counts.unique()) == {10}
    assert test["userId"].nunique() == 610
    assert len(train) + len(test) == len(ratings)


def test_holdout_is_the_most_recent_and_disjoint(split, ratings):
    train, test = split
    train_pairs = set(zip(train["userId"], train["movieId"]))
    test_pairs = set(zip(test["userId"], test["movieId"]))
    assert not (train_pairs & test_pairs), "a held-out rating leaked into training"
    user = test["userId"].iloc[0]
    latest_train = train[train["userId"] == user]["timestamp"].max()
    assert test[test["userId"] == user]["timestamp"].min() >= latest_train


def test_users_with_too_few_ratings_are_dropped(ratings):
    train, test = leave_last_out(ratings, holdout=5, min_ratings=100)
    assert train["userId"].nunique() < 610
    assert train["userId"].nunique() == test["userId"].nunique()


def test_metrics_hand_computed():
    ranked = [5, 9, 1, 7]
    relevant = {9, 1, 42}
    assert precision_at_k(ranked, relevant, 2) == 0.5
    assert recall_at_k(ranked, relevant, 4) == pytest.approx(2 / 3)
    assert average_precision_at_k(ranked, relevant, 4) == pytest.approx((1 / 2 + 2 / 3) / 3)
    assert ndcg_at_k([9, 5], {9}, 2) == pytest.approx(1.0)
    # three relevant items but only two slots: the ideal still has two
    assert ndcg_at_k([9, 5], relevant, 2) == pytest.approx(1 / (1 + 1 / np.log2(3)))
    assert ndcg_at_k([5, 7], relevant, 2) == 0.0


def test_popularity_ranks_by_rating_count(split, ratings):
    train, _ = split
    model = PopularityRecommender().fit(train)
    counts = train.groupby("movieId").size()
    top = model.items_[int(np.argmax(model.scores_))]
    assert counts[top] == counts.max()


def test_item_item_neighbours_and_scoring(split):
    train, _ = split
    model = ItemItemCF(neighbours=20).fit(train)
    assert model.similarity_.shape == (len(model.items_), len(model.items_))
    assert model.similarity_.diagonal().sum() == 0
    row = model.similarity_[0].toarray().ravel()
    assert (row > 0).sum() <= 20
    user = train["userId"].iloc[0]
    scores = model.score_items(user, train)
    assert scores.shape == (len(model.items_),)
    assert scores.min() >= 0


def test_svd_shapes_and_scores(split):
    train, _ = split
    model = SVDRecommender(components=16).fit(train)
    assert model.factors_.shape == (train["userId"].nunique(), 16)
    scores = model.score_items(train["userId"].iloc[0], train)
    assert scores.shape == (len(model.items_),)


def test_evaluate_model_reports_every_metric(split, movies):
    train, test = split
    result = evaluate_model(SVDRecommender(components=16), train, test, k=10,
                            catalogue=len(movies))
    assert result["users_evaluated"] == 610
    for key in ("recall@10", "precision@10", "ndcg@10", "map@10", "coverage"):
        assert 0.0 <= result[key] <= 1.0
    assert result["recall@10"] > 0.01


def test_cli_evaluate_prints_json():
    out = subprocess.run([sys.executable, "-m", "recsys", "evaluate", "--k", "5"],
                         cwd=ROOT, capture_output=True, text=True, check=True)
    payload = json.loads(out.stdout)
    assert payload["k"] == 5
    assert len(payload["results"]) == 3


def test_demo_payload_is_real_and_consistent():
    demo = json.loads((ROOT / "docs" / "demo.json").read_text())
    assert len(demo["users"]) == 40
    for user in demo["users"][:5]:
        assert len(user["recommendations"]) == demo["k"]
        assert len({r["movieId"] for r in user["recommendations"]}) == demo["k"]
        assert all(r["title"] for r in user["recommendations"])
        seen = {m["movieId"] for m in user["recently_rated"]}
        assert not seen & {r["movieId"] for r in user["recommendations"]}
    assert demo["metrics"] and demo["similar"]


def test_api_endpoints():
    from app import app
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    recs = client.get("/recommend/1?k=5").json()
    assert len(recs) == 5 and all(r["title"] for r in recs)
    assert client.get("/recommend/999999").status_code == 404
    sim = client.get("/similar/1?k=3").json()
    assert len(sim) <= 3
    assert client.get("/similar/99999999").status_code == 404
