"""Three recommenders, from the dumbest baseline up.

All of them score every candidate item for a user; the caller removes items the
user has already seen. Keeping the interface identical is what makes the
comparison in the README fair.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD


class PopularityRecommender:
    """Rank by how many people rated the item. The baseline to beat."""

    name = "popularity"

    def fit(self, train: pd.DataFrame) -> "PopularityRecommender":
        self.items_ = np.sort(train["movieId"].unique())
        counts = train.groupby("movieId").size().reindex(self.items_, fill_value=0)
        self.scores_ = counts.to_numpy(dtype=float)
        return self

    def score_items(self, user_id: int, train: pd.DataFrame) -> np.ndarray:
        return self.scores_


class ItemItemCF:
    """Item-item cosine similarity on binary interactions, top-N neighbours.

    Binarising (rather than using the rating value) is deliberate: implicit
    feedback similarity is more robust on a dataset where most ratings are 3-4.
    """

    name = "item_item_cf"

    def __init__(self, neighbours: int = 100, min_item_ratings: int = 5):
        self.neighbours = neighbours
        self.min_item_ratings = min_item_ratings

    def fit(self, train: pd.DataFrame) -> "ItemItemCF":
        # Items with a handful of ratings have no co-raters, so they have no
        # neighbours and can never be scored. Restrict the catalogue to items
        # with at least ``min_item_ratings`` ratings; this is stated in the README.
        counts = train.groupby("movieId").size()
        keep = set(counts[counts >= self.min_item_ratings].index)
        train = train[train["movieId"].isin(keep)]
        self.users_ = np.sort(train["userId"].unique())
        self.items_ = np.sort(train["movieId"].unique())
        self.user_index_ = {u: i for i, u in enumerate(self.users_)}
        self.item_index_ = {m: i for i, m in enumerate(self.items_)}

        rows = train["userId"].map(self.user_index_).to_numpy()
        cols = train["movieId"].map(self.item_index_).to_numpy()
        binary = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)),
                                   shape=(len(self.users_), len(self.items_)))
        norms = np.sqrt(np.asarray(binary.sum(axis=0)).ravel())
        norms[norms == 0] = 1.0
        normalised = binary.multiply(sparse.csr_matrix(1.0 / norms)).tocsr()
        similarity = (normalised.T @ normalised).tocsr()
        similarity.setdiag(0)
        similarity.eliminate_zeros()

        # keep only the strongest neighbours of each item
        kept = []
        for item in range(similarity.shape[0]):
            start, end = similarity.indptr[item], similarity.indptr[item + 1]
            row = similarity.indices[start:end]
            values = similarity.data[start:end]
            if len(values) > self.neighbours:
                top = np.argpartition(-values, self.neighbours)[: self.neighbours]
                row, values = row[top], values[top]
            kept.append((item, row, values))
        indptr = [0]
        indices, data = [], []
        for _, row, values in kept:
            indices.extend(row.tolist())
            data.extend(values.tolist())
            indptr.append(len(indices))
        self.similarity_ = sparse.csr_matrix(
            (np.asarray(data), np.asarray(indices), np.asarray(indptr)),
            shape=similarity.shape)
        self.binary_ = binary
        return self

    def score_items(self, user_id: int, train: pd.DataFrame) -> np.ndarray:
        user_row = self.binary_[self.user_index_[user_id]]
        scores = (user_row @ self.similarity_).toarray()
        return scores.ravel()


class SVDRecommender:
    """Truncated SVD on the binarised user-item matrix (a latent-factor model)."""

    name = "svd"

    def __init__(self, components: int = 32, seed: int = 0):
        self.components = components
        self.seed = seed

    def fit(self, train: pd.DataFrame) -> "SVDRecommender":
        self.users_ = np.sort(train["userId"].unique())
        self.items_ = np.sort(train["movieId"].unique())
        self.user_index_ = {u: i for i, u in enumerate(self.users_)}
        self.item_index_ = {m: i for i, m in enumerate(self.items_)}
        rows = train["userId"].map(self.user_index_).to_numpy()
        cols = train["movieId"].map(self.item_index_).to_numpy()
        matrix = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)),
                                   shape=(len(self.users_), len(self.items_)))
        self.svd_ = TruncatedSVD(n_components=self.components, random_state=self.seed)
        self.factors_ = self.svd_.fit_transform(matrix)
        self.components_ = self.svd_.components_
        return self

    def score_items(self, user_id: int, train: pd.DataFrame) -> np.ndarray:
        return self.factors_[self.user_index_[user_id]] @ self.components_
