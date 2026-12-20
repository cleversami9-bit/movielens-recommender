"""Leave-last-out evaluation shared by every model."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import (average_precision_at_k, mean, ndcg_at_k, precision_at_k,
                      recall_at_k)


def evaluate_model(model, train: pd.DataFrame, test: pd.DataFrame, k: int = 10,
                   catalogue: int | None = None) -> dict:
    """Rank every unseen item for each test user and score the top k."""
    model.fit(train)
    seen = train.groupby("userId")["movieId"].apply(set).to_dict()
    items = model.items_

    recalls, precisions, ndcgs, aps = [], [], [], []
    recommended = set()
    for user_id, group in test.groupby("userId"):
        relevant = set(group["movieId"])
        if not relevant:
            continue
        scores = model.score_items(user_id, train)
        already = seen.get(user_id, set())
        order = np.argsort(-scores)
        ranked = []
        for index in order:
            movie = int(items[index])
            if movie in already:
                continue
            ranked.append(movie)
            if len(ranked) == k:
                break
        if not ranked:
            continue
        recommended.update(ranked)
        recalls.append(recall_at_k(ranked, relevant, k))
        precisions.append(precision_at_k(ranked, relevant, k))
        ndcgs.append(ndcg_at_k(ranked, relevant, k))
        aps.append(average_precision_at_k(ranked, relevant, k))

    size = catalogue if catalogue is not None else len(items)
    return {
        "model": model.name,
        "users_evaluated": len(recalls),
        f"recall@{k}": round(mean(recalls), 4),
        f"precision@{k}": round(mean(precisions), 4),
        f"ndcg@{k}": round(mean(ndcgs), 4),
        f"map@{k}": round(mean(aps), 4),
        "coverage": round(len(recommended) / size, 4),
    }


def evaluate_all(models, train: pd.DataFrame, test: pd.DataFrame, k: int = 10,
                 catalogue: int | None = None) -> dict:
    rows = [evaluate_model(m, train, test, k, catalogue) for m in models]
    return {"k": k, "protocol": "leave-last-10-out per user, users with >=20 ratings",
            "results": rows}
