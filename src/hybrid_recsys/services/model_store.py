"""Model lifecycle: build immutable snapshots and swap them in atomically.

A request always works on one complete, immutable :class:`ModelSnapshot`. Rebuilding
constructs a *new* snapshot first and only then replaces the old one, so readers never
see a half-built model, and a failed rebuild leaves the previous snapshot in service.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from hybrid_recsys.data.db import Database
from hybrid_recsys.data.matrices import build_interaction_matrix
from hybrid_recsys.data.repositories import (
    InteractionRepository,
    OpportunityRepository,
    UserRepository,
)
from hybrid_recsys.domain.models import Opportunity
from hybrid_recsys.domain.text import build_item_texts
from hybrid_recsys.exceptions import NoOpportunitiesError
from hybrid_recsys.features.vectorizers import TfidfVectorizerModel
from hybrid_recsys.logging_config import get_logger
from hybrid_recsys.recommenders.collaborative import ItemItemCollaborativeRecommender
from hybrid_recsys.recommenders.content import ContentRecommender
from hybrid_recsys.recommenders.pipeline import HybridRecommender
from hybrid_recsys.recommenders.popularity import PopularityRecommender

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True, eq=False)
class ModelSnapshot:
    """Everything needed to answer recommendation requests, frozen at build time."""

    # Position in this tuple is the item index used by the recommenders.
    opportunities: tuple[Opportunity, ...]
    recommender: HybridRecommender
    built_at: datetime
    n_interactions: int


@dataclass(frozen=True, slots=True)
class ModelStatus:
    """A cheap, serialisable summary for readiness checks."""

    ready: bool
    stale: bool
    built_at: datetime | None
    opportunities: int
    interactions: int


def build_snapshot(db: Database) -> ModelSnapshot:
    """Read the database and train every model.

    Raises :class:`NoOpportunitiesError` when the catalogue is empty.
    """
    started = time.perf_counter()

    opportunities = OpportunityRepository(db).list_all()
    if not opportunities:
        raise NoOpportunitiesError()

    vectorizer = TfidfVectorizerModel()
    item_matrix = vectorizer.fit_transform(build_item_texts(opportunities))

    interactions = InteractionRepository(db).list_all()
    matrix, mappings = build_interaction_matrix(
        opportunity_ids=[o.opportunity_id for o in opportunities],
        interactions=interactions,
    )

    recommender = HybridRecommender(
        content=ContentRecommender(item_matrix),
        collaborative=ItemItemCollaborativeRecommender().fit(matrix),
        popularity=PopularityRecommender.from_matrix(matrix),
        vectorizer=vectorizer,
        item_matrix=item_matrix,
        interactions=matrix,
        mappings=mappings,
        user_profiles={profile.user_id: profile for profile in UserRepository(db).list_all()},
    )

    logger.info(
        "Models built: %d opportunities, %d interactions, %d users with interactions (%.0f ms).",
        len(opportunities),
        len(interactions),
        matrix.shape[0],
        (time.perf_counter() - started) * 1000,
    )
    return ModelSnapshot(
        opportunities=tuple(opportunities),
        recommender=recommender,
        built_at=datetime.now(UTC),
        n_interactions=len(interactions),
    )


class ModelStore:
    """Holds the current snapshot; thread-safe, lazily built, atomically replaced."""

    def __init__(self, builder: Callable[[], ModelSnapshot]) -> None:
        self._builder = builder
        self._build_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._snapshot: ModelSnapshot | None = None
        self._data_version = 0
        self._stale = False

    @property
    def snapshot(self) -> ModelSnapshot | None:
        """The current snapshot, or ``None`` if nothing has been built yet."""
        return self._snapshot

    def get(self) -> ModelSnapshot:
        """Return the current snapshot, building it first if there is none.

        Concurrent first requests wait for a single build instead of each running one.
        """
        snapshot = self._snapshot
        if snapshot is not None:
            return snapshot
        with self._build_lock:
            snapshot = self._snapshot
            if snapshot is None:
                snapshot = self._build_and_install()
            return snapshot

    def rebuild(self) -> ModelSnapshot:
        """Build a fresh snapshot and swap it in. On failure the old one stays active."""
        with self._build_lock:
            return self._build_and_install()

    def mark_stale(self) -> None:
        """Record that the database changed after the current snapshot was built."""
        with self._state_lock:
            self._data_version += 1
            self._stale = True

    def status(self) -> ModelStatus:
        snapshot = self._snapshot
        if snapshot is None:
            return ModelStatus(False, self._stale, None, 0, 0)
        return ModelStatus(
            ready=True,
            stale=self._stale,
            built_at=snapshot.built_at,
            opportunities=len(snapshot.opportunities),
            interactions=snapshot.n_interactions,
        )

    def _build_and_install(self) -> ModelSnapshot:
        with self._state_lock:
            version_at_start = self._data_version
        snapshot = self._builder()
        with self._state_lock:
            self._snapshot = snapshot
            # Writes that landed while we were building are not in this snapshot.
            self._stale = self._data_version != version_at_start
        return snapshot