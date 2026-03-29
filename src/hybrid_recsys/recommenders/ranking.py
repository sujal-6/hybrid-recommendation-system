"""Shared helpers for turning a score vector into a ranked top-k list."""

from __future__ import annotations

from collections.abc import Collection

import numpy as np
from numpy.typing import NDArray


def mask_indices(scores: NDArray[np.float64], indices: Collection[int]) -> None:
    """Set ``scores[i] = -inf`` in place for every in-range index in ``indices``.

    Used to exclude items (for example ones the user has already seen) before
    ranking. Out-of-range indices are ignored instead of raising ``IndexError``.
    """
    if not indices:
        return
    idx = np.fromiter(indices, dtype=np.intp, count=len(indices))
    idx = idx[(idx >= 0) & (idx < scores.shape[0])]
    scores[idx] = -np.inf


def top_k_indices(scores: NDArray[np.float64], k: int) -> NDArray[np.intp]:
    """Return the indices of the ``k`` highest *finite* scores, best first.

    Non-finite scores (``-inf`` for excluded items, ``NaN``) are never returned, so
    callers cannot leak excluded items into later stages. Ties are broken by the
    lower index, which makes results deterministic.
    """
    flat = np.asarray(scores, dtype=np.float64).ravel()
    finite = np.flatnonzero(np.isfinite(flat))
    if k <= 0 or finite.size == 0:
        return np.empty(0, dtype=np.intp)
    order = np.lexsort((finite, -flat[finite]))
    return finite[order[:k]].astype(np.intp, copy=False)
