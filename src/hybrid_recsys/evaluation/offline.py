"""Offline evaluation of the recommenders (``hybrid-recsys-evaluate``).

Models are trained on the training split only, with exactly the same wiring the API
uses, and scored on the held-out interactions. A popularity baseline and the two
single-source variants are reported next to the hybrid so the numbers have context.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from hybrid_recsys.config import get_settings
from hybrid_recsys.data.db import Database
from hybrid_recsys.data.matrices import InteractionMappings
from hybrid_recsys.data.repositories import (
    InteractionRepository,
    OpportunityRepository,
    UserRepository,
)
from hybrid_recsys.domain.models import Interaction
from hybrid_recsys.evaluation.metrics import (
    f1_score_at_k,
    mrr,
    ndcg,
    precision_at_k,
    recall_at_k,
)
from hybrid_recsys.evaluation.splits import SplitStrategy, split_interactions
from hybrid_recsys.exceptions import InvalidInputError, NoOpportunitiesError, RecsysError
from hybrid_recsys.logging_config import configure_logging, get_logger
from hybrid_recsys.recommenders.factory import build_hybrid_recommender

logger = get_logger(__name__)

Ranker = Callable[[int], list[int]]


@dataclass(frozen=True, slots=True)
class MetricSummary:
    """Mean ranking metrics of one model over the evaluated users."""

    name: str
    users: int
    precision: float
    recall: float
    f1: float
    ndcg: float
    mrr: float


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Everything needed to interpret and reproduce one evaluation run."""

    k: int
    split: str
    test_size: float
    seed: int
    train_interactions: int
    test_interactions: int
    users_evaluated: int
    results: tuple[MetricSummary, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def format(self) -> str:
        """Render a fixed-width text table."""
        k = self.k
        lines = [
            f"Offline evaluation  split={self.split}  K={k}  seed={self.seed}"
            + (f"  test_size={self.test_size}" if self.split == "random" else ""),
            f"Train interactions: {self.train_interactions} | "
            f"Test interactions: {self.test_interactions} | Users evaluated: {self.users_evaluated}",
            "",
            f"{'Model':<20}{f'Precision@{k}':>14}{f'Recall@{k}':>12}{f'F1@{k}':>10}"
            f"{f'NDCG@{k}':>10}{'MRR':>10}",
            "-" * 76,
        ]
        for r in self.results:
            lines.append(
                f"{r.name:<20}{r.precision:>14.4f}{r.recall:>12.4f}{r.f1:>10.4f}"
                f"{r.ndcg:>10.4f}{r.mrr:>10.4f}"
            )
        return "\n".join(lines)


def build_ground_truth(
    test: Iterable[Interaction], mappings: InteractionMappings
) -> dict[int, set[int]]:
    """Map each user to the item indices they interacted with in the test set.

    Users without any training history (not in ``mappings``) are left out, and so are
    test interactions with opportunities that are not in the catalogue.
    """
    truth: dict[int, set[int]] = defaultdict(set)
    for interaction in test:
        column = mappings.opportunity_id_to_col.get(interaction.opportunity_id)
        if column is not None and interaction.user_id in mappings.user_id_to_row:
            truth[interaction.user_id].add(column)
    return dict(truth)


def evaluate_ranker(name: str, rank: Ranker, truth: dict[int, set[int]], k: int) -> MetricSummary:
    """Average the ranking metrics of ``rank(user_id)`` over every user in ``truth``."""
    precision: list[float] = []
    recall: list[float] = []
    f1: list[float] = []
    gain: list[float] = []
    reciprocal: list[float] = []
    for user_id, relevant in sorted(truth.items()):
        ranked = rank(user_id)
        precision.append(precision_at_k(ranked, relevant, k))
        recall.append(recall_at_k(ranked, relevant, k))
        f1.append(f1_score_at_k(ranked, relevant, k))
        gain.append(ndcg(ranked, relevant, k))
        reciprocal.append(mrr(ranked, relevant))
    return MetricSummary(
        name=name,
        users=len(truth),
        precision=float(np.mean(precision)),
        recall=float(np.mean(recall)),
        f1=float(np.mean(f1)),
        ndcg=float(np.mean(gain)),
        mrr=float(np.mean(reciprocal)),
    )


def run_evaluation(
    db: Database,
    *,
    k: int = 5,
    alpha: float = 0.5,
    split: SplitStrategy = "random",
    test_size: float = 0.2,
    seed: int = 42,
    min_train_interactions: int = 2,
) -> EvaluationReport:
    """Train on a split of the stored interactions and score the held-out part."""
    if k < 1:
        raise InvalidInputError(f"k must be at least 1, got {k!r}.")

    opportunities = OpportunityRepository(db).list_all()
    if not opportunities:
        raise NoOpportunitiesError()
    interactions = InteractionRepository(db).list_all()
    if not interactions:
        raise InvalidInputError("No interactions found; cannot evaluate.")

    parts = split_interactions(
        interactions,
        strategy=split,
        test_size=test_size,
        seed=seed,
        min_train_interactions=min_train_interactions,
    )
    profiles = {p.user_id: p for p in UserRepository(db).list_all()}
    recommender = build_hybrid_recommender(
        opportunities=opportunities, interactions=parts.train, user_profiles=profiles
    )
    truth = build_ground_truth(parts.test, recommender.mappings)
    if not truth:
        raise InvalidInputError("No users with both training history and test interactions.")

    seen: dict[int, set[int]] = defaultdict(set)
    for interaction in parts.train:
        column = recommender.mappings.opportunity_id_to_col.get(interaction.opportunity_id)
        if column is not None:
            seen[interaction.user_id].add(column)

    def popularity(user_id: int) -> list[int]:
        hits = recommender.popularity.recommend(k=k, exclude=seen.get(user_id, ()))
        return [hit.item_idx for hit in hits]

    def hybrid(weight: float) -> Ranker:
        def rank(user_id: int) -> list[int]:
            hits = recommender.recommend(user_id=user_id, k=k, alpha=weight)
            return [hit.item_idx for hit in hits]

        return rank

    results = (
        evaluate_ranker("popularity", popularity, truth, k),
        evaluate_ranker("content_only", hybrid(1.0), truth, k),
        evaluate_ranker("collaborative_only", hybrid(0.0), truth, k),
        evaluate_ranker(f"hybrid(alpha={alpha:g})", hybrid(alpha), truth, k),
    )
    return EvaluationReport(
        k=k,
        split=split,
        test_size=test_size,
        seed=seed,
        train_interactions=len(parts.train),
        test_interactions=len(parts.test),
        users_evaluated=len(truth),
        results=results,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hybrid-recsys-evaluate",
        description="Evaluate the recommenders on a held-out part of the interactions.",
    )
    parser.add_argument("--db", type=Path, help="SQLite database file (default: from settings).")
    parser.add_argument("-k", type=int, default=5, help="List length K (default: 5).")
    parser.add_argument("--alpha", type=float, default=0.5, help="Hybrid weight (default: 0.5).")
    parser.add_argument("--split", choices=["random", "leave_one_out"], default="random")
    parser.add_argument("--test-size", type=float, default=0.2, help="For --split random.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", action="store_true", help="Print JSON instead of a table.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    args = build_parser().parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level, json_format=settings.log_json)
    try:
        report = run_evaluation(
            Database(args.db or settings.database_path),
            k=args.k,
            alpha=args.alpha,
            split=args.split,
            test_size=args.test_size,
            seed=args.seed,
        )
    except RecsysError as exc:
        logger.error("Evaluation failed: %s", exc)
        return 1
    print(json.dumps(report.to_dict(), indent=2) if args.json else report.format())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
