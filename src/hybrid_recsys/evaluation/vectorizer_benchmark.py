"""Compare text vectorisers for content-based recommendation (``hybrid-recsys-benchmark``).

Each vectoriser represents the catalogue; a user's training history is turned into a
query and the user's already-seen items are excluded before ranking. Metrics are
computed against the held-out interactions and written as an HTML report.
"""

from __future__ import annotations

import argparse
import html
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from hybrid_recsys.config import get_settings
from hybrid_recsys.data.db import Database
from hybrid_recsys.data.matrices import build_interaction_matrix
from hybrid_recsys.data.repositories import InteractionRepository, OpportunityRepository
from hybrid_recsys.evaluation.offline import Ranker, build_ground_truth, evaluate_ranker
from hybrid_recsys.evaluation.splits import SplitStrategy, split_interactions
from hybrid_recsys.exceptions import InvalidInputError, NoOpportunitiesError, RecsysError
from hybrid_recsys.features.vectorizers import (
    SbertVectorizerModel,
    TfidfSvdVectorizerModel,
    TfidfVectorizerModel,
    Vectorizer,
)
from hybrid_recsys.logging_config import configure_logging, get_logger
from hybrid_recsys.recommenders.factory import build_hybrid_recommender
from hybrid_recsys.recommenders.pipeline import HybridRecommender

logger = get_logger(__name__)

DEFAULT_REPORT_PATH = Path("reports") / "vectorization_report.html"


@dataclass(frozen=True, slots=True)
class VectorizerResult:
    """Metrics for one vectoriser, or the reason it could not be evaluated."""

    name: str
    users: int = 0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    ndcg: float = 0.0
    error: str | None = None


def default_vectorizers() -> dict[str, Callable[[], Vectorizer]]:
    """The vectorisers compared by default. SBERT needs the optional ``sbert`` extra."""
    return {
        "TF-IDF": TfidfVectorizerModel,
        "TF-IDF+SVD": lambda: TfidfSvdVectorizerModel(n_components=128),
        "SBERT": SbertVectorizerModel,
    }


def _content_only_ranker(recommender: HybridRecommender, k: int) -> Ranker:
    """Rank by content similarity alone (``alpha=1``), using the user's training history."""

    def rank(user_id: int) -> list[int]:
        hits = recommender.recommend(user_id=user_id, k=k, alpha=1.0)
        return [hit.item_idx for hit in hits]

    return rank


def run_benchmark(
    db: Database,
    *,
    k: int = 5,
    split: SplitStrategy = "random",
    test_size: float = 0.2,
    seed: int = 42,
    vectorizers: Mapping[str, Callable[[], Vectorizer]] | None = None,
) -> list[VectorizerResult]:
    """Evaluate every vectoriser on the same split.

    A vectoriser that cannot run (for example SBERT without ``sentence-transformers``)
    is reported with its error instead of aborting the whole comparison.
    """
    if k < 1:
        raise InvalidInputError(f"k must be at least 1, got {k!r}.")

    opportunities = OpportunityRepository(db).list_all()
    if not opportunities:
        raise NoOpportunitiesError()
    interactions = InteractionRepository(db).list_all()
    if not interactions:
        raise InvalidInputError("No interactions found; cannot evaluate.")

    parts = split_interactions(interactions, strategy=split, test_size=test_size, seed=seed)
    _, mappings = build_interaction_matrix(
        opportunity_ids=[o.opportunity_id for o in opportunities], interactions=parts.train
    )
    truth = build_ground_truth(parts.test, mappings)
    if not truth:
        raise InvalidInputError("No users with both training history and test interactions.")

    results: list[VectorizerResult] = []
    for name, factory in (vectorizers or default_vectorizers()).items():
        logger.info("Evaluating %s", name)
        try:
            # No stored profiles: queries come from each user's training history only.
            recommender = build_hybrid_recommender(
                opportunities=opportunities,
                interactions=parts.train,
                user_profiles={},
                vectorizer=factory(),
            )

            summary = evaluate_ranker(name, _content_only_ranker(recommender, k), truth, k)
        except (RecsysError, OSError) as exc:
            logger.warning("%s skipped: %s", name, exc)
            results.append(VectorizerResult(name=name, error=str(exc)))
            continue
        results.append(
            VectorizerResult(
                name=name,
                users=summary.users,
                precision=summary.precision,
                recall=summary.recall,
                f1=summary.f1,
                ndcg=summary.ndcg,
            )
        )
    return results


_STYLE = """
body { font-family: Arial, sans-serif; margin: 2rem; background-color: #f5f5f5; }
.container { max-width: 900px; margin: 0 auto; background: white; padding: 2rem;
  border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
h1 { color: #333; border-bottom: 3px solid #4CAF50; padding-bottom: 0.5rem; }
h2 { color: #555; margin-top: 2rem; }
table { border-collapse: collapse; width: 100%; margin-top: 1rem; }
th, td { border: 1px solid #ddd; padding: 0.75rem; text-align: center; }
th { background-color: #4CAF50; color: white; font-weight: bold; }
tr:nth-child(even) { background-color: #f9f9f9; }
.metric { font-weight: bold; color: #2196F3; }
.skipped { color: #999; font-style: italic; }
.summary { margin-top: 2rem; padding: 1rem; background-color: #e8f5e9;
  border-left: 4px solid #4CAF50; }
"""


def render_html_report(
    results: Sequence[VectorizerResult], *, k: int, generated_at: datetime
) -> str:
    """Render the comparison as a standalone HTML page. All dynamic text is escaped."""
    rows: list[str] = []
    for r in results:
        name = html.escape(r.name)
        if r.error is not None:
            rows.append(
                f"<tr><td><strong>{name}</strong></td>"
                f'<td colspan="4" class="skipped">Not evaluated: {html.escape(r.error)}</td></tr>'
            )
        else:
            rows.append(
                f"<tr><td><strong>{name}</strong></td>"
                f'<td class="metric">{r.precision:.4f}</td>'
                f'<td class="metric">{r.recall:.4f}</td>'
                f'<td class="metric">{r.f1:.4f}</td>'
                f'<td class="metric">{r.ndcg:.4f}</td></tr>'
            )

    evaluated = [r for r in results if r.error is None]
    if evaluated:
        best = max(evaluated, key=lambda r: r.f1)
        best_line = (
            f"<p><strong>Best performing vectorizer:</strong> {html.escape(best.name)} "
            f"(F1-Score: {best.f1:.4f})</p>"
        )
    else:
        best_line = "<p>No vectorizer could be evaluated.</p>"

    stamp = generated_at.strftime("%Y-%m-%d %H:%M:%S %Z").strip()
    body = "\n".join(rows)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Vectorization Comparison Report</title>
<style>{_STYLE}</style>
</head>
<body>
<div class="container">
<h1>Vectorization Comparison Report</h1>
<p><strong>Evaluation cut-off:</strong> K = {k}</p>
<p><strong>Generated:</strong> {html.escape(stamp)}</p>
<h2>Performance metrics</h2>
<table>
<thead><tr><th>Vectorizer</th><th>Precision@K</th><th>Recall@K</th><th>F1-Score@K</th>\
<th>NDCG@K</th></tr></thead>
<tbody>
{body}
</tbody>
</table>
<div class="summary">
<h2>Summary</h2>
{best_line}
<ul>
<li><strong>TF-IDF:</strong> fast, interpretable, a good baseline for text similarity.</li>
<li><strong>TF-IDF + SVD:</strong> dimensionality reduction can help generalisation on sparse data.</li>
<li><strong>SBERT:</strong> semantic embeddings capture meaning better but cost more to compute.</li>
</ul>
</div>
</div>
</body>
</html>
"""


def write_report(results: Sequence[VectorizerResult], output_path: Path, *, k: int) -> Path:
    """Write the HTML report, creating parent directories, and return its path."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        render_html_report(results, k=k, generated_at=datetime.now(UTC)), encoding="utf-8"
    )
    return output_path


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        prog="hybrid-recsys-benchmark",
        description="Compare text vectorisers for content-based recommendation.",
    )
    parser.add_argument("--db", type=Path, help="SQLite database file (default: from settings).")
    parser.add_argument("-k", type=int, default=5, help="List length K (default: 5).")
    parser.add_argument("--split", choices=["random", "leave_one_out"], default="random")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_REPORT_PATH, help="HTML report path."
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level, json_format=settings.log_json)
    try:
        results = run_benchmark(
            Database(args.db or settings.database_path),
            k=args.k,
            split=args.split,
            seed=args.seed,
        )
    except RecsysError as exc:
        logger.error("Benchmark failed: %s", exc)
        return 1

    path = write_report(results, args.output, k=args.k)
    for r in results:
        if r.error is not None:
            print(f"{r.name}: not evaluated ({r.error})")
        else:
            print(f"{r.name}: F1={r.f1:.4f}  NDCG={r.ndcg:.4f}  users={r.users}")
    print(f"Report saved to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
