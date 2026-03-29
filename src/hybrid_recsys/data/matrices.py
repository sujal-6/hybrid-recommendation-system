"""Build the sparse user-item matrix used by the collaborative models."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from hybrid_recsys.domain.models import Interaction
from hybrid_recsys.exceptions import InvalidInputError


@dataclass(frozen=True, slots=True)
class InteractionMappings:
    """Translation between database IDs and matrix row/column positions."""

    user_id_to_row: dict[int, int]
    row_to_user_id: dict[int, int]
    opportunity_id_to_col: dict[int, int]
    col_to_opportunity_id: dict[int, int]


def build_interaction_matrix(
    *,
    opportunity_ids: Sequence[int],
    interactions: Iterable[Interaction],
) -> tuple[csr_matrix, InteractionMappings]:
    """Return ``(R, mappings)`` where ``R[u, i]`` is the total weight of user ``u`` on item ``i``.

    Columns follow the order of ``opportunity_ids`` (the item-matrix row order).
    Rows are the users that have at least one interaction, sorted by ID. Repeated
    interactions of one user with one item are summed. Interactions with unknown
    opportunities are ignored.
    """
    ids = [int(oid) for oid in opportunity_ids]
    if len(set(ids)) != len(ids):
        raise InvalidInputError("opportunity_ids contains duplicates.")

    opportunity_id_to_col = {oid: col for col, oid in enumerate(ids)}
    col_to_opportunity_id = {col: oid for oid, col in opportunity_id_to_col.items()}
    known = [i for i in interactions if i.opportunity_id in opportunity_id_to_col]

    if not known:
        mappings = InteractionMappings({}, {}, opportunity_id_to_col, col_to_opportunity_id)
        return csr_matrix((0, len(ids))), mappings

    user_ids = sorted({i.user_id for i in known})
    user_id_to_row = {uid: row for row, uid in enumerate(user_ids)}
    row_to_user_id = {row: uid for uid, row in user_id_to_row.items()}

    rows = np.fromiter((user_id_to_row[i.user_id] for i in known), dtype=np.int64, count=len(known))
    cols = np.fromiter(
        (opportunity_id_to_col[i.opportunity_id] for i in known), dtype=np.int64, count=len(known)
    )
    data = np.fromiter((i.weight for i in known), dtype=np.float64, count=len(known))

    matrix = csr_matrix((data, (rows, cols)), shape=(len(user_ids), len(ids)))
    mappings = InteractionMappings(
        user_id_to_row, row_to_user_id, opportunity_id_to_col, col_to_opportunity_id
    )
    return matrix, mappings
