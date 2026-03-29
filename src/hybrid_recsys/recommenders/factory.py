"""One place that wires the models together.

The API, the offline evaluation and the vectoriser benchmark all build a
:class:`HybridRecommender` through :func:`build_hybrid_recommender`, so what is
evaluated offline is exactly what is served.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

from hybrid_recsys.data.matrices import build_interaction_matrix
from hybrid_recsys.domain.models import Interaction, Opportunity, UserProfile
from hybrid_recsys.domain.text import build_item_texts
from hybrid_recsys.exceptions import NoOpportunitiesError
from hybrid_recsys.features.vectorizers import TfidfVectorizerModel, Vectorizer
from hybrid_recsys.recommenders.collaborative import ItemItemCollaborativeRecommender
from hybrid_recsys.recommenders.content import ContentRecommender
from hybrid_recsys.recommenders.pipeline import HybridRecommender
from hybrid_recsys.recommenders.popularity import PopularityRecommender


def build_hybrid_recommender(
    *,
    opportunities: Sequence[Opportunity],
    interactions: Iterable[Interaction],
    user_profiles: Mapping[int, UserProfile],
    vectorizer: Vectorizer | None = None,
) -> HybridRecommender:
    """Fit every model on the given data and return the combined recommender.

    Item index ``i`` of the recommender refers to ``opportunities[i]``. Pass
    ``vectorizer`` to swap the text representation (the default is TF-IDF).
    """
    if not opportunities:
        raise NoOpportunitiesError()

    text_model = vectorizer or TfidfVectorizerModel()
    item_matrix = text_model.fit_transform(build_item_texts(opportunities))
    matrix, mappings = build_interaction_matrix(
        opportunity_ids=[o.opportunity_id for o in opportunities],
        interactions=interactions,
    )
    return HybridRecommender(
        content=ContentRecommender(item_matrix),
        collaborative=ItemItemCollaborativeRecommender().fit(matrix),
        popularity=PopularityRecommender.from_matrix(matrix),
        vectorizer=text_model,
        item_matrix=item_matrix,
        interactions=matrix,
        mappings=mappings,
        user_profiles=user_profiles,
    )
