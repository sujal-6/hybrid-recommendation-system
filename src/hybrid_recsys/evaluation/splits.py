"""Train/test splits of interaction data for offline evaluation."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.model_selection import train_test_split

from hybrid_recsys.domain.models import Interaction
from hybrid_recsys.exceptions import InvalidInputError

SplitStrategy = Literal["random", "leave_one_out"]


@dataclass(frozen=True, slots=True)
class InteractionSplit:
    """Disjoint train and test interactions over the same set of users."""

    train: list[Interaction]
    test: list[Interaction]


def split_interactions(
    interactions: Iterable[Interaction],
    *,
    strategy: SplitStrategy = "random",
    test_size: float = 0.2,
    seed: int = 42,
    min_train_interactions: int = 2,
) -> InteractionSplit:
    """Split interactions into train and test sets.

    * ``"random"``: a random share (``test_size``) of all interactions is held out.
      Same partition as ``sklearn.model_selection.train_test_split`` with ``seed``.
    * ``"leave_one_out"``: each user's most recent interaction is held out (by
      timestamp, else by position). Deterministic; ``seed`` and ``test_size`` are unused.

    Users left with fewer than ``min_train_interactions`` training interactions are
    removed from both sets, so every test user has history to learn from.
    """
    if min_train_interactions < 1:
        raise InvalidInputError("min_train_interactions must be at least 1.")
    items = list(interactions)

    if strategy == "random":
        train, test = _random_split(items, test_size=test_size, seed=seed)
    elif strategy == "leave_one_out":
        train, test = _leave_one_out_split(items, min_train_interactions)
    else:
        raise InvalidInputError(f"Unknown split strategy {strategy!r}.")

    counts = Counter(i.user_id for i in train)
    keep = {user for user, n in counts.items() if n >= min_train_interactions}
    return InteractionSplit(
        train=[i for i in train if i.user_id in keep],
        test=[i for i in test if i.user_id in keep],
    )


def _random_split(
    items: list[Interaction], *, test_size: float, seed: int
) -> tuple[list[Interaction], list[Interaction]]:
    if not 0.0 < test_size < 1.0:
        raise InvalidInputError(f"test_size must be between 0 and 1, got {test_size!r}.")
    if len(items) < 2:
        raise InvalidInputError("At least 2 interactions are needed to split into train and test.")
    train_idx, test_idx = train_test_split(
        np.arange(len(items)), test_size=test_size, random_state=seed
    )
    return [items[i] for i in train_idx], [items[i] for i in test_idx]


def _leave_one_out_split(
    items: list[Interaction], min_train_interactions: int
) -> tuple[list[Interaction], list[Interaction]]:
    by_user: dict[int, list[Interaction]] = defaultdict(list)
    for interaction in items:
        by_user[interaction.user_id].append(interaction)

    train: list[Interaction] = []
    test: list[Interaction] = []
    for history in by_user.values():
        if len(history) <= min_train_interactions:
            train.extend(history)
            continue
        latest = max(range(len(history)), key=lambda pos: (_timestamp(history[pos]), pos))
        test.append(history[latest])
        train.extend(h for pos, h in enumerate(history) if pos != latest)
    return train, test


def _timestamp(interaction: Interaction) -> float:
    return interaction.ts.timestamp() if interaction.ts is not None else -math.inf
