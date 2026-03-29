"""Content-based filtering: cosine similarity between a query vector and item vectors."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from scipy import sparse
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

from hybrid_recsys.domain.models import RecommendationReason, ScoredItem
from hybrid_recsys.recommenders.ranking import mask_indices, top_k_indices

# scipy ships no type information, so ``csr_matrix`` is ``Any`` for mypy.
Matrix: TypeAlias = "csr_matrix | np.ndarray"


@dataclass(frozen=True, slots=True, eq=False)
class ContentRecommender:
    """Rank items by cosine similarity to a query vector."""

    item_matrix: Matrix

    def recommend(
        self,
        query_vector: Matrix,
        *,
        k: int = 10,
        exclude: Collection[int] = (),
    ) -> list[ScoredItem]:
        """Return up to ``k`` items, best first, never including ``exclude``."""
        query = query_vector if sparse.issparse(query_vector) else np.asarray(query_vector)
        if query.ndim == 1:
            query = query.reshape(1, -1)

        sims = np.asarray(cosine_similarity(query, self.item_matrix), dtype=np.float64).ravel()
        mask_indices(sims, exclude)

        return [
            ScoredItem(int(i), float(sims[i]), RecommendationReason.CONTENT)
            for i in top_k_indices(sims, k)
        ]
