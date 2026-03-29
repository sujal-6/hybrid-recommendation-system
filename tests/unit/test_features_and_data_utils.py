"""Vectorisers, the interaction matrix, train/test splits and ranking metrics."""

from __future__ import annotations

import math
import sys
from collections import Counter
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from hybrid_recsys.data.matrices import build_interaction_matrix
from hybrid_recsys.domain import Interaction
from hybrid_recsys.evaluation.metrics import (
    average_precision_at_k,
    f1_score_at_k,
    mrr,
    ndcg,
    precision_at_k,
    recall_at_k,
)
from hybrid_recsys.evaluation.splits import split_interactions
from hybrid_recsys.exceptions import ConfigurationError, InvalidInputError, ModelNotReadyError
from hybrid_recsys.features.vectorizers import (
    SbertVectorizerModel,
    TfidfSvdVectorizerModel,
    TfidfVectorizerModel,
    basic_preprocess,
)


# --- text preprocessing -------------------------------------------------------------
def test_preprocess_lowercases_and_strips_urls_and_punctuation() -> None:
    assert basic_preprocess("Visit https://x.io NOW!!  Python-3") == "visit now python 3"
    assert basic_preprocess(None) == ""  # type: ignore[arg-type]


# --- TF-IDF -------------------------------------------------------------------------
def test_tfidf_query_vectors_live_in_the_corpus_space() -> None:
    model = TfidfVectorizerModel()
    corpus = model.fit_transform(["python machine learning", "sql dashboards", "grant writing"])
    query = model.transform(["python"])
    assert query.shape == (1, corpus.shape[1])
    assert "python" in model.feature_names


def test_unfitted_vectorisers_refuse_to_transform() -> None:
    with pytest.raises(ModelNotReadyError):
        TfidfVectorizerModel().transform(["x"])
    with pytest.raises(ModelNotReadyError):
        TfidfSvdVectorizerModel().transform(["x"])


def test_stop_word_only_corpus_still_works() -> None:
    """Regression (D8): a corpus of only stop words used to crash with 'empty vocabulary'."""
    model = TfidfVectorizerModel()
    matrix = model.fit_transform(["Only one"])
    assert matrix.shape[0] == 1
    assert matrix.nnz > 0
    assert model.transform(["only"]).nnz > 0


@pytest.mark.parametrize("corpus", [[""], ["   ", "!!!"], []])
def test_corpus_without_any_words_gives_a_clear_error(corpus: list[str]) -> None:
    with pytest.raises(InvalidInputError, match="no usable words"):
        TfidfVectorizerModel().fit_transform(corpus)


# --- TF-IDF + SVD -------------------------------------------------------------------
def test_svd_queries_have_the_same_dimension_as_the_corpus() -> None:
    """Regression (D7): a single query used to come back in the full TF-IDF space."""
    rng = np.random.default_rng(0)
    words = [f"w{i}" for i in range(400)]
    corpus = [" ".join(rng.choice(words, 30)) for _ in range(60)]

    model = TfidfSvdVectorizerModel(n_components=16)
    vectors = model.fit_transform(corpus)
    assert vectors.shape == (60, 16)
    assert model.transform(["w1 w2 w3"]).shape == (1, 16)
    assert model.transform(["w1", "w2", "w3"]).shape == (3, 16)
    assert np.allclose(model.transform(corpus[:3]), vectors[:3], atol=1e-4)
    assert np.array_equal(TfidfSvdVectorizerModel(n_components=16).fit_transform(corpus), vectors)


def test_svd_falls_back_to_plain_tfidf_consistently_on_tiny_corpora() -> None:
    model = TfidfSvdVectorizerModel()
    vectors = model.fit_transform(["python sql", "java spark", "python java"])
    assert model.transform(["python"]).shape[1] == vectors.shape[1]


def test_sbert_without_the_optional_package_raises_a_helpful_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # makes the import fail
    with pytest.raises(ConfigurationError, match=r"\.\[sbert\]"):
        SbertVectorizerModel().fit_transform(["anything"])


# --- interaction matrix -----------------------------------------------------------------
def test_matrix_sums_repeats_ignores_unknown_items_and_maps_ids() -> None:
    matrix, mappings = build_interaction_matrix(
        opportunity_ids=[10, 20, 30],
        interactions=[
            Interaction(7, 10, weight=1.0),
            Interaction(7, 10, weight=2.0),  # repeated pair: summed
            Interaction(5, 30, weight=4.0),
            Interaction(5, 999, weight=1.0),  # unknown opportunity: ignored
        ],
    )
    assert matrix.shape == (2, 3)
    assert mappings.user_id_to_row == {5: 0, 7: 1}  # rows sorted by user ID
    assert mappings.opportunity_id_to_col == {10: 0, 20: 1, 30: 2}
    assert matrix[1, 0] == 3.0
    assert matrix[0, 2] == 4.0
    assert matrix.nnz == 2


def test_matrix_without_usable_interactions_is_empty_but_correctly_shaped() -> None:
    for interactions in ([], [Interaction(1, 12345)]):
        matrix, mappings = build_interaction_matrix(
            opportunity_ids=[1, 2], interactions=interactions
        )
        assert matrix.shape == (0, 2)
        assert mappings.user_id_to_row == {}


def test_matrix_rejects_duplicate_opportunity_ids() -> None:
    with pytest.raises(InvalidInputError):
        build_interaction_matrix(opportunity_ids=[1, 1], interactions=[])


# --- splits -----------------------------------------------------------------------------
@pytest.fixture
def history() -> list[Interaction]:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    return [
        Interaction(user, item, ts=start + timedelta(hours=user * 10 + item))
        for user in range(8)
        for item in range(6)
    ]


def test_random_split_matches_scikit_learn(history: list[Interaction]) -> None:
    parts = split_interactions(
        history, strategy="random", test_size=0.2, seed=42, min_train_interactions=1
    )
    train_idx, test_idx = train_test_split(np.arange(len(history)), test_size=0.2, random_state=42)
    assert [history.index(i) for i in parts.train] == train_idx.tolist()
    assert [history.index(i) for i in parts.test] == test_idx.tolist()
    assert not {id(i) for i in parts.train} & {id(i) for i in parts.test}


def test_users_with_too_little_training_history_are_dropped_everywhere(
    history: list[Interaction],
) -> None:
    parts = split_interactions(history, strategy="random", seed=1, min_train_interactions=5)
    counts = Counter(i.user_id for i in parts.train)
    assert all(count >= 5 for count in counts.values())
    assert {i.user_id for i in parts.test} <= set(counts)


def test_leave_one_out_holds_out_each_users_latest_interaction(history: list[Interaction]) -> None:
    parts = split_interactions(history, strategy="leave_one_out")
    assert Counter(i.user_id for i in parts.test) == dict.fromkeys(range(8), 1)
    for held_out in parts.test:
        latest = max(i.ts for i in history if i.user_id == held_out.user_id and i.ts)
        assert held_out.ts == latest
    assert split_interactions(history, strategy="leave_one_out").test == parts.test


@pytest.mark.parametrize(
    "kwargs",
    [{"test_size": 0}, {"test_size": 1.0}, {"strategy": "nope"}, {"min_train_interactions": 0}],
)
def test_invalid_split_arguments(history: list[Interaction], kwargs: dict[str, object]) -> None:
    with pytest.raises(InvalidInputError):
        split_interactions(history, **kwargs)  # type: ignore[arg-type]


def test_too_few_interactions_cannot_be_split() -> None:
    with pytest.raises(InvalidInputError):
        split_interactions([Interaction(1, 1)])


# --- metrics ----------------------------------------------------------------------------
def test_metrics_match_hand_computed_values() -> None:
    ranked, relevant = [1, 2, 3], {1, 3}
    assert precision_at_k(ranked, relevant, 3) == pytest.approx(2 / 3)
    assert recall_at_k(ranked, relevant, 3) == 1.0
    assert f1_score_at_k(ranked, relevant, 3) == pytest.approx(0.8)
    assert mrr([5, 1, 3], relevant) == 0.5
    assert average_precision_at_k(ranked, relevant, 3) == pytest.approx((1 + 2 / 3) / 2)
    ideal = 1 / math.log2(2) + 1 / math.log2(3)
    assert ndcg(ranked, relevant, 3) == pytest.approx((1 / math.log2(2) + 1 / math.log2(4)) / ideal)


def test_metrics_accept_lists_and_handle_empty_ground_truth() -> None:
    assert precision_at_k([1, 2], [1], 2) == 0.5
    for metric in (precision_at_k, recall_at_k, ndcg, f1_score_at_k):
        assert metric([1], set(), 1) == 0.0
    assert mrr([1], set()) == 0.0
    assert precision_at_k([1], {1}, 0) == 0.0
