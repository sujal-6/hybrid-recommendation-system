"""Item-item collaborative filtering for implicit feedback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

import numpy as np
from scipy import sparse
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize

from hybrid_recsys.domain.models import RecommendationReason, ScoredItem
from hybrid_recsys.exceptions import ModelNotReadyError
from hybrid_recsys.recommenders.ranking import mask_indices, top_k_indices


@dataclass(slots=True, eq=False)
class ItemItemCollaborativeRecommender:
    """Recommend items whose user profiles resemble those of the user's history."""

    # Shape (n_items, n_users); rows are L2-normalised. ``None`` until ``fit`` is called.
    item_profiles: csr_matrix | None = None

    def fit(self, R: csr_matrix) -> Self:
        """Learn item profiles from the user-item matrix ``R`` (n_users x n_items).

        With no users at all there is nothing to learn from; the model is still
        marked as fitted and simply returns no recommendations.
        """
        if R.shape[0] == 0:
            self.item_profiles = sparse.csr_matrix((R.shape[1], 0))
        else:
            self.item_profiles = normalize(R.T.tocsr(), norm="l2", axis=1)
        return self

    def recommend(
        self,
        user_row: int,
        R: csr_matrix,
        *,
        k: int = 10,
        exclude_seen: bool = True,
    ) -> list[ScoredItem]:
        """Return up to ``k`` items for the user at row ``user_row`` of ``R``."""
        if self.item_profiles is None:
            raise ModelNotReadyError("Collaborative model is not fitted.")
        if user_row < 0 or user_row >= R.shape[0]:
            return []

        row = R.getrow(user_row)
        history_items = row.indices
        if history_items.size == 0:
            return []

        # score(i) = sum_j w_j * <profile_j, profile_i>
        #          = < sum_j w_j * profile_j , profile_i >
        # so build the weighted user vector first instead of an (|history| x n_items) matrix.
        weights = sparse.csr_matrix(np.asarray(row.data, dtype=np.float64).reshape(1, -1))
        user_vector = weights @ self.item_profiles[history_items]
        scores = np.asarray((user_vector @ self.item_profiles.T).toarray(), dtype=np.float64)
        scores = scores.ravel()

        if exclude_seen:
            mask_indices(scores, history_items.tolist())

        return [
            ScoredItem(int(i), float(scores[i]), RecommendationReason.COLLABORATIVE)
            for i in top_k_indices(scores, k)
        ]
