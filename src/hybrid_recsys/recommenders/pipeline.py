"""The hybrid recommender: orchestrates content, collaborative and popularity models."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy import sparse
from scipy.sparse import csr_matrix

from hybrid_recsys.data.matrices import InteractionMappings
from hybrid_recsys.domain.models import RecommendationReason, ScoredItem, UserProfile
from hybrid_recsys.exceptions import InvalidInputError
from hybrid_recsys.features.vectorizers import Vectorizer
from hybrid_recsys.recommenders.collaborative import ItemItemCollaborativeRecommender
from hybrid_recsys.recommenders.content import ContentRecommender, Matrix
from hybrid_recsys.recommenders.fusion import weighted_hybrid
from hybrid_recsys.recommenders.popularity import PopularityRecommender

# Each sub-model proposes this many times ``k`` candidates before fusion.
_CANDIDATE_MULTIPLIER = 4


class HybridRecommender:
    """Blend content-based and collaborative scores, falling back to popularity."""

    def __init__(
        self,
        *,
        content: ContentRecommender,
        collaborative: ItemItemCollaborativeRecommender,
        popularity: PopularityRecommender,
        vectorizer: Vectorizer,
        item_matrix: Matrix,
        interactions: csr_matrix,
        mappings: InteractionMappings,
        user_profiles: Mapping[int, UserProfile],
    ) -> None:
        self.content = content
        self.collaborative = collaborative
        self.popularity = popularity
        self.vectorizer = vectorizer
        self.item_matrix = item_matrix
        self.interactions = interactions
        self.mappings = mappings
        self.user_profiles = user_profiles

    def recommend(
        self,
        *,
        user_id: int | None = None,
        query: str | None = None,
        k: int = 10,
        alpha: float = 0.5,
    ) -> list[ScoredItem]:
        """Return up to ``k`` recommendations, best first.

        ``alpha`` weights content (1.0) against collaborative (0.0) scores. Items
        the user has already interacted with are never returned.
        """
        if k < 1:
            raise InvalidInputError(f"k must be at least 1, got {k!r}.")
        if not 0.0 <= alpha <= 1.0:
            raise InvalidInputError(f"alpha must be between 0 and 1, got {alpha!r}.")

        user_row = self.mappings.user_id_to_row.get(int(user_id)) if user_id is not None else None
        seen = self._seen_item_indices(user_row)
        candidates = k * _CANDIDATE_MULTIPLIER

        content_scores: dict[int, float] = {}
        query_vector = self._content_query_vector(query=query, user_row=user_row, user_id=user_id)
        if query_vector is not None:
            hits = self.content.recommend(query_vector, k=candidates, exclude=seen)
            content_scores = {hit.item_idx: hit.score for hit in hits}

        collab_scores: dict[int, float] = {}
        if user_row is not None:
            hits = self.collaborative.recommend(user_row, self.interactions, k=candidates)
            collab_scores = {hit.item_idx: hit.score for hit in hits}

        if not content_scores and not collab_scores:
            return self.popularity.recommend(k=k, exclude=seen)

        ranked = weighted_hybrid(content_scores, collab_scores, alpha)
        return [
            ScoredItem(item_idx, score, self._reason(item_idx, content_scores, collab_scores))
            for item_idx, score in ranked[:k]
        ]

    @staticmethod
    def _reason(
        item_idx: int,
        content_scores: Mapping[int, float],
        collab_scores: Mapping[int, float],
    ) -> RecommendationReason:
        in_content = item_idx in content_scores
        in_collab = item_idx in collab_scores
        if in_content and not in_collab:
            return RecommendationReason.CONTENT
        if in_collab and not in_content:
            return RecommendationReason.COLLABORATIVE
        return RecommendationReason.HYBRID

    def _seen_item_indices(self, user_row: int | None) -> set[int]:
        if user_row is None:
            return set()
        return {int(i) for i in self.interactions.getrow(user_row).indices}

    def _content_query_vector(
        self,
        *,
        query: str | None,
        user_row: int | None,
        user_id: int | None,
    ) -> Matrix | None:
        """Pick the best available description of what the user wants.

        Priority: explicit query, then the stored profile text, then a weighted
        centroid of the items the user interacted with.
        """
        if query and query.strip():
            return self.vectorizer.transform([query])

        if user_id is not None:
            profile = self.user_profiles.get(int(user_id))
            if profile is not None and profile.profile_text.strip():
                return self.vectorizer.transform([profile.profile_text])

        if user_row is not None:
            row = self.interactions.getrow(user_row)
            if row.nnz > 0:
                return self._weighted_centroid(row.indices, row.data)

        return None

    def _weighted_centroid(self, item_indices: np.ndarray, weights: np.ndarray) -> Matrix:
        """Weighted sum of item vectors as a ``(1, dim)`` matrix.

        Built with a matrix product so the result is a CSR matrix or ndarray,
        never ``np.matrix`` (which scikit-learn rejects).
        """
        w = np.asarray(weights, dtype=np.float64).reshape(1, -1)
        if sparse.issparse(self.item_matrix):
            selected = sparse.csr_matrix(self.item_matrix)[item_indices]
            return sparse.csr_matrix(sparse.csr_matrix(w) @ selected)
        return w @ np.asarray(self.item_matrix)[item_indices]
