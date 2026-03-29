"""Popularity baseline, used as the cold-start fallback."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from hybrid_recsys.domain.models import RecommendationReason, ScoredItem
from hybrid_recsys.recommenders.ranking import mask_indices, top_k_indices


@dataclass(frozen=True, slots=True, eq=False)
class PopularityRecommender:
    """Rank items by the total interaction weight they received."""

    item_popularity: NDArray[np.float64]

    @classmethod
    def from_matrix(cls, R: csr_matrix) -> Self:
        """Compute per-item popularity once from the user-item matrix ``R``."""
        return cls(np.asarray(R.sum(axis=0), dtype=np.float64).ravel())

    def recommend(self, *, k: int = 10, exclude: Collection[int] = ()) -> list[ScoredItem]:
        """Return up to ``k`` most popular items; empty when there are no interactions."""
        if not np.any(self.item_popularity > 0):
            return []

        scores = self.item_popularity.copy()
        mask_indices(scores, exclude)
        return [
            ScoredItem(int(i), float(scores[i]), RecommendationReason.POPULAR)
            for i in top_k_indices(scores, k)
        ]
