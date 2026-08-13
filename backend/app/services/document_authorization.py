"""Ownership checks for stored documents.

One uploader's documents must not be readable by anyone else. That rule is
enforced here, in one place, rather than at each route: the endpoints that read
documents — the listing, the suggestion route and chat — previously each carried
their own variation of the check, and chat carried none at all, which is exactly
the shape of bug a single helper prevents.

Two conventions matter:

**Everything fails closed.** A document whose ``owner_id`` is ``None`` belongs
to nobody and is denied to everybody. Entries written before ownership was
recorded therefore become unreachable rather than public, which is the safe
direction to be wrong in. They are not deleted, so assigning them an owner later
restores access.

**Denial is reported as absence.** A caller asking for someone else's document
gets the same 404 as one asking for a document that was never uploaded. A 403
would confirm the id is real, which is a small disclosure but a free one to
avoid: the caller's remedy is identical either way.
"""

import logging

from app.api.dependencies import Caller
from app.schemas.document import DocumentCatalogEntry
from app.services.document_catalog_service import DocumentCatalogService
from app.utils.exceptions import DocumentCatalogNotFoundError

logger = logging.getLogger(__name__)


def owns(caller: Caller, entry: DocumentCatalogEntry) -> bool:
    """Returns True when this caller may read this document.

    Args:
        caller: The resolved caller, from ``get_caller``.
        entry: The catalog entry to test.

    Returns:
        bool: True only if the entry records an owner and it is this caller.
    """
    # An unowned entry matches nobody. Checked explicitly rather than relying on
    # the comparison below, so that a caller whose owner_key somehow computed to
    # None could still never match one.
    if entry.owner_id is None:
        return False

    return entry.owner_id == caller.owner_key


def visible_documents(
    caller: Caller,
    catalog_service: DocumentCatalogService,
) -> list[DocumentCatalogEntry]:
    """Returns every catalogued document this caller owns, newest first.

    Args:
        caller: The resolved caller.
        catalog_service: The catalog to read from.

    Returns:
        list[DocumentCatalogEntry]: The caller's own entries, in the order
            ``list_all`` produced them (created_at descending).
    """
    return [entry for entry in catalog_service.list_all() if owns(caller, entry)]


def owned_document_ids(
    caller: Caller,
    catalog_service: DocumentCatalogService,
) -> list[str]:
    """Returns the ids of every document this caller owns.

    Used to scope an unfiltered question: a chat request that names no document
    must still only reach the caller's own material, so the retrieval layer is
    given this list rather than being left to search the whole index.
    """
    return [entry.document_id for entry in visible_documents(caller, catalog_service)]


def assert_can_access(
    caller: Caller,
    document_id: str,
    catalog_service: DocumentCatalogService,
) -> DocumentCatalogEntry:
    """Asserts the caller owns ``document_id``, and returns its catalog entry.

    Returning the entry is deliberate: the callers that need this check also
    need the entry, and handing it back means the catalog is read once rather
    than once for the check and again for the data.

    Args:
        caller: The resolved caller.
        document_id: The document the caller is asking for.
        catalog_service: The catalog to read from.

    Returns:
        DocumentCatalogEntry: The entry, once ownership is established.

    Raises:
        DocumentCatalogNotFoundError: If no such document exists, or it exists
            but belongs to someone else. The two are deliberately
            indistinguishable to the caller.
        DocumentCatalogCorruptError: If the entry exists but cannot be parsed.
            Not masked as a 404 — the document is genuinely there and the
            operator needs to see that it is damaged.
    """
    # Propagates DocumentCatalogNotFoundError unchanged when there is no entry,
    # which is the same error, and the same 404, that a denial produces below.
    entry = catalog_service.read(document_id)

    if not owns(caller, entry):
        logger.warning(
            "document_access_denied | document_id=%s | owner_id=%s | caller=%s",
            document_id,
            entry.owner_id or "none",
            "guest" if caller.is_guest else "user",
        )
        raise DocumentCatalogNotFoundError(
            f"No document with id '{document_id}' is available to this caller."
        )

    return entry
