"""The application-facing facade used by the API, the CLIs and the dashboard."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

from hybrid_recsys.config import Settings
from hybrid_recsys.data.db import Database
from hybrid_recsys.data.repositories import (
    InteractionRepository,
    OpportunityRepository,
    UserRepository,
)
from hybrid_recsys.data.seed import seed_from_csv
from hybrid_recsys.domain.models import (
    Interaction,
    Opportunity,
    RecommendationReason,
    UserProfile,
)
from hybrid_recsys.logging_config import get_logger
from hybrid_recsys.services.model_store import (
    ModelSnapshot,
    ModelStatus,
    ModelStore,
    build_snapshot,
)

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class RecommendedOpportunity:
    """A recommendation resolved to its opportunity."""

    opportunity: Opportunity
    score: float
    reason: RecommendationReason | None


class RecommendationService:
    """Owns the database, the repositories and the model store."""

    def __init__(self, db: Database, store: ModelStore | None = None) -> None:
        self._db = db
        self._opportunities = OpportunityRepository(db)
        self._users = UserRepository(db)
        self._interactions = InteractionRepository(db)
        self._store = store or ModelStore(lambda: build_snapshot(db))

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        """Open the configured database and seed it from CSV if enabled and empty."""
        db = Database(settings.database_path)
        if settings.seed_on_startup:
            report = seed_from_csv(
                db,
                opportunities_csv=settings.opportunities_csv_path,
                interactions_csv=settings.interactions_csv_path,
            )
            logger.info("Seed check: %s", report)
        return cls(db)

    # --- reads -------------------------------------------------------------
    def recommend(
        self,
        *,
        user_id: int | None = None,
        query: str | None = None,
        k: int = 5,
        alpha: float = 0.5,
    ) -> list[RecommendedOpportunity]:
        """Recommend opportunities; builds the models on first use."""
        snapshot = self._store.get()
        hits = snapshot.recommender.recommend(user_id=user_id, query=query, k=k, alpha=alpha)
        return [
            RecommendedOpportunity(snapshot.opportunities[hit.item_idx], hit.score, hit.reason)
            for hit in hits
        ]

    def status(self) -> ModelStatus:
        return self._store.status()

    # --- writes (models are rebuilt on reload) -------------------------------
    def upsert_user(self, profile: UserProfile) -> None:
        self._users.upsert(profile)
        self._store.mark_stale()

    def upsert_opportunity(self, opportunity: Opportunity) -> None:
        self._opportunities.upsert(opportunity)
        self._store.mark_stale()

    def record_interaction(self, interaction: Interaction) -> None:
        self._interactions.add(interaction)
        self._store.mark_stale()

    def reload(self) -> ModelSnapshot:
        """Rebuild the models from the current database contents."""
        return self._store.rebuild()
