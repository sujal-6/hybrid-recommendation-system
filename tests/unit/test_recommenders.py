"""Ranking helpers, score fusion, the three recommenders and the hybrid pipeline."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from hybrid_recsys.domain import (
    Interaction,
    Opportunity,
    RecommendationReason,
    UserProfile,
)
from hybrid_recsys.exceptions import InvalidInputError, ModelNotReadyError
from hybrid_recsys.recommenders.collaborative import ItemItemCollaborativeRecommender
from hybrid_recsys.recommenders.content import ContentRecommender
from hybrid_recsys.recommenders.factory import build_hybrid_recommender
from hybrid_recsys.recommenders.fusion import min_max_normalize, weighted_hybrid
from hybrid_recsys.recommenders.pipeline import HybridRecommender
from hybrid_recsys.recommenders.popularity import PopularityRecommender
from hybrid_recsys.recommenders.ranking import mask_indices, top_k_indices


# --- ranking ------------------------------------------------------------------------
def test_top_k_returns_only_finite_scores_best_first_with_stable_ties() -> None:
    scores = np.array([1.0, np.nan, 3.0, -np.inf, 3.0, 2.0])
    assert top_k_indices(scores, 10).tolist() == [2, 4, 5, 0]
    assert top_k_indices(scores, 2).tolist() == [2, 4]


@pytest.mark.parametrize("k", [0, -1])
def test_top_k_with_non_positive_k_is_empty(k: int) -> None:
    assert top_k_indices(np.array([1.0, 2.0]), k).size == 0


def test_mask_indices_ignores_out_of_range_values() -> None:
    scores = np.zeros(3)
    mask_indices(scores, [0, 99, -1])
    assert np.isneginf(scores[0])
    assert scores[1] == 0
    assert scores[2] == 0


# --- fusion -------------------------------------------------------------------------
def test_normalisation_scales_and_drops_non_finite_scores() -> None:
    assert min_max_normalize({1: float("-inf"), 2: float("nan"), 3: 2.0, 4: 4.0}) == {
        3: 0.0,
        4: 1.0,
    }
    assert min_max_normalize({}) == {}


def test_identical_scores_are_not_promoted_to_full_weight() -> None:
    """Regression (D2b): all-zero scores used to be mapped to 1.0 for every item."""
    assert min_max_normalize({1: 0.0, 2: 0.0}) == {1: 0.0, 2: 0.0}
    assert min_max_normalize({1: 0.5}) == {1: 1.0}


def test_alpha_selects_content_or_collaborative_and_is_validated() -> None:
    assert weighted_hybrid({1: 1.0}, {2: 1.0}, 1.0)[0][0] == 1
    assert weighted_hybrid({1: 1.0}, {2: 1.0}, 0.0)[0][0] == 2
    for bad in (-0.1, 1.5):
        with pytest.raises(InvalidInputError):
            weighted_hybrid({}, {}, bad)


# --- individual recommenders ----------------------------------------------------------
def test_content_recommender_excludes_items_and_accepts_np_matrix() -> None:
    items = sparse.random(25, 50, density=0.2, random_state=1, format="csr")
    query = sparse.random(1, 50, density=0.3, random_state=2, format="csr")
    model = ContentRecommender(items)

    hits = model.recommend(query, k=10, exclude={3, 4, 9999})
    assert len(hits) == 10
    assert not {h.item_idx for h in hits} & {3, 4}
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)

    assert model.recommend(np.matrix(query.todense()), k=3)  # np.matrix is converted, not rejected


def test_collaborative_scores_match_a_dense_reference() -> None:
    rng = np.random.default_rng(0)
    dense = (rng.random((30, 40)) > 0.8) * rng.integers(1, 4, (30, 40)).astype(float)
    ratings = sparse.csr_matrix(dense)
    model = ItemItemCollaborativeRecommender().fit(ratings)

    profiles = dense.T / np.maximum(np.linalg.norm(dense.T, axis=1, keepdims=True), 1e-12)
    for user in range(30):
        history = np.flatnonzero(dense[user])
        if history.size == 0:
            assert model.recommend(user, ratings, k=40) == []
            continue
        expected = dense[user, history] @ (profiles[history] @ profiles.T)
        expected[history] = -np.inf
        for hit in model.recommend(user, ratings, k=40):
            assert hit.score == pytest.approx(expected[hit.item_idx], abs=1e-6)
            assert hit.item_idx not in history


def test_collaborative_edge_cases() -> None:
    ratings = sparse.csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0]]))
    with pytest.raises(ModelNotReadyError):
        ItemItemCollaborativeRecommender().recommend(0, ratings)

    model = ItemItemCollaborativeRecommender().fit(ratings)
    assert model.recommend(-1, ratings) == []
    assert model.recommend(99, ratings) == []

    empty = sparse.csr_matrix((0, 5))
    assert ItemItemCollaborativeRecommender().fit(empty).recommend(0, empty) == []


def test_popularity_ranks_by_total_weight_and_respects_exclusions() -> None:
    model = PopularityRecommender.from_matrix(sparse.csr_matrix(np.array([[1.0, 0, 2], [1, 1, 0]])))
    assert [(h.item_idx, h.score) for h in model.recommend(k=5)] == [(0, 2.0), (2, 2.0), (1, 1.0)]
    assert [h.item_idx for h in model.recommend(k=5, exclude={0})] == [2, 1]
    assert PopularityRecommender.from_matrix(sparse.csr_matrix((2, 3))).recommend() == []


# --- hybrid pipeline -----------------------------------------------------------------
@pytest.fixture
def tiny_catalogue() -> list[Opportunity]:
    return [
        Opportunity(1, "ML Engineer", "build ml models python", ("python",), "Tech"),
        Opportunity(2, "Data Analyst", "sql dashboards", ("sql",), "Tech"),
        Opportunity(3, "Python Intern", "python scripts learning", ("python",), "Tech"),
        Opportunity(4, "Grant Writer", "write grants nonprofit", ("writing",), "Nonprofit"),
    ]


@pytest.fixture
def tiny_history() -> list[Interaction]:
    return [Interaction(u, o) for u, o in [(1, 1), (1, 3), (2, 1), (2, 2), (3, 1)]]


@pytest.fixture
def tiny_recommender(
    tiny_catalogue: list[Opportunity], tiny_history: list[Interaction]
) -> HybridRecommender:
    return build_hybrid_recommender(
        opportunities=tiny_catalogue, interactions=tiny_history, user_profiles={}
    )


def test_history_without_a_query_works(tiny_recommender: HybridRecommender) -> None:
    """Regression (D1): the centroid used to be an np.matrix and crashed scikit-learn."""
    hits = tiny_recommender.recommend(user_id=1, k=3)
    assert hits
    assert all(np.isfinite(h.score) for h in hits)


def test_small_catalogue_never_leaks_seen_items_or_nan(tiny_recommender: HybridRecommender) -> None:
    """Regression (D2): -inf for seen items used to reach fusion and produce NaN scores."""
    hits = tiny_recommender.recommend(user_id=1, query="python", k=3)
    assert all(np.isfinite(h.score) for h in hits)
    assert not {h.item_idx for h in hits} & {0, 2}  # user 1 saw items 0 and 2


@pytest.mark.parametrize("user_id", [1, 2, 3])
@pytest.mark.parametrize("k", [1, 2, 10])
@pytest.mark.parametrize("alpha", [0.0, 0.3, 1.0])
@pytest.mark.parametrize("query", [None, "python", "grants"])
def test_invariants_hold_for_every_combination(
    tiny_recommender: HybridRecommender,
    user_id: int,
    k: int,
    alpha: float,
    query: str | None,
) -> None:
    row = tiny_recommender.mappings.user_id_to_row[user_id]
    seen = {int(i) for i in tiny_recommender.interactions.getrow(row).indices}
    hits = tiny_recommender.recommend(user_id=user_id, query=query, k=k, alpha=alpha)
    assert len(hits) <= k
    assert not {h.item_idx for h in hits} & seen
    assert all(np.isfinite(h.score) for h in hits)


def test_cold_start_falls_back_to_popularity(tiny_recommender: HybridRecommender) -> None:
    unknown = tiny_recommender.recommend(user_id=99, k=2)
    assert [h.reason for h in unknown] == [RecommendationReason.POPULAR] * 2
    assert tiny_recommender.recommend(k=1)[0].item_idx == 0


def test_query_and_profile_text_drive_content_matches(
    tiny_catalogue: list[Opportunity], tiny_history: list[Interaction]
) -> None:
    recommender = build_hybrid_recommender(
        opportunities=tiny_catalogue,
        interactions=tiny_history,
        user_profiles={99: UserProfile(99, profile_text="grants nonprofit")},
    )
    assert recommender.recommend(query="python", k=2)[0].reason is RecommendationReason.CONTENT
    assert recommender.recommend(user_id=99, k=1)[0].item_idx == 3


def test_invalid_arguments_are_rejected(tiny_recommender: HybridRecommender) -> None:
    with pytest.raises(InvalidInputError):
        tiny_recommender.recommend(k=0)
    with pytest.raises(InvalidInputError):
        tiny_recommender.recommend(alpha=2.0)


def test_catalogue_without_interactions_still_answers_queries(
    tiny_catalogue: list[Opportunity],
) -> None:
    recommender = build_hybrid_recommender(
        opportunities=tiny_catalogue, interactions=[], user_profiles={}
    )
    assert recommender.recommend(k=3) == []
    assert recommender.recommend(query="python", k=2)
    assert recommender.recommend(user_id=5, k=2) == []
