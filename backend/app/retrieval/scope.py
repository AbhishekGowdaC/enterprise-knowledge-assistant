"""
Qdrant filters that decide which chunks a user is allowed to retrieve.

Two kinds of chunk live in the shared collection:

* shared chunks - no ``user_id`` in the payload (organisation-wide documents)
* private chunks - ``user_id`` equals the uploading user's id

A user may see shared chunks plus their own. Nobody may see another
user's private chunks. Every retrieval path must go through these helpers.
"""

from qdrant_client import models

OWNER_FIELD = "user_id"


def _is_shared() -> models.IsEmptyCondition:
    """Matches points with no owner (missing, null or empty `user_id`)."""
    return models.IsEmptyCondition(
        is_empty=models.PayloadField(key=OWNER_FIELD),
    )


def visible_to(user_id: int | None) -> models.Filter:
    """
    Chunks the given user may retrieve.

    With ``user_id=None`` only shared chunks are visible. That is the safe
    default: forgetting to pass a user can never expose private documents.
    """
    conditions: list[models.Condition] = [_is_shared()]

    if user_id is not None:
        conditions.append(
            models.FieldCondition(
                key=OWNER_FIELD,
                match=models.MatchValue(value=user_id),
            )
        )

    return models.Filter(should=conditions)


def shared_only() -> models.Filter:
    """Only organisation-wide chunks."""
    return models.Filter(must=[_is_shared()])
