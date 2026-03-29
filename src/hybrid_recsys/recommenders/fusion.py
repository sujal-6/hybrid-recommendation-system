"""Score fusion for the hybrid recommender."""

from __future__ import annotations

import math
from collections.abc import Mapping

from hybrid_recsys.exceptions import InvalidInputError


def min_max_normalize(scores: Mapping[int, float]) -> dict[int, float]:
    """Scale scores to [0, 1]; non-finite scores are dropped.

    When every score is identical, the scores carry no ranking information: they
    map to 1.0 if positive (a lone genuine match) and to 0.0 otherwise, so a set
    of all-zero scores can no longer be promoted to full weight.
    """
    finite = {item: float(score) for item, score in scores.items() if math.isfinite(score)}
    if not finite:
        return {}

    lo, hi = min(finite.values()), max(finite.values())
    if hi == lo:
        return dict.fromkeys(finite, 1.0 if hi > 0 else 0.0)

    span = hi - lo
    return {item: (score - lo) / span for item, score in finite.items()}


def weighted_hybrid(
    content: Mapping[int, float],
    collaborative: Mapping[int, float],
    alpha: float = 0.5,
) -> list[tuple[int, float]]:
    """Blend two score maps: ``alpha * content + (1 - alpha) * collaborative``.

    ``alpha=1`` uses content only and ``alpha=0`` collaborative only. Returns
    ``(item_idx, score)`` pairs, best first; ties are broken by the lower index.
    """
    if not 0.0 <= alpha <= 1.0:
        raise InvalidInputError(f"alpha must be between 0 and 1, got {alpha!r}.")

    content_norm = min_max_normalize(content)
    collab_norm = min_max_normalize(collaborative)
    final = {
        item: alpha * content_norm.get(item, 0.0) + (1.0 - alpha) * collab_norm.get(item, 0.0)
        for item in content_norm.keys() | collab_norm.keys()
    }
    return sorted(final.items(), key=lambda pair: (-pair[1], pair[0]))
