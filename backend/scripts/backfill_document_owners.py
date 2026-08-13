"""Assign an owner to catalog entries written before ownership was recorded.

Documents are now owned: the listing, suggestion and chat routes return only
what the calling account uploaded. Entries written before that change carry no
``owner_id``, so they belong to nobody and are reachable by nobody — the safe
default, but it leaves real documents stranded.

This script adopts those entries into an account, in two steps:

1. **The catalog entry** gets ``owner_id``, which restores the listing and the
   per-document routes immediately.
2. **The vectors** must be rebuilt, because ``owner_id`` is written into each
   vector's metadata at ingestion time and the retrieval filter excludes
   anything lacking it. Until that happens an adopted document is visible but
   answers nothing. Pass ``--reingest`` to do it, which needs the embedding
   model and the vector store to be reachable.

Usage::

    # See what would change. Touches nothing.
    python scripts/backfill_document_owners.py --owner <user-uuid> --dry-run

    # Rewrite the catalog entries only.
    python scripts/backfill_document_owners.py --owner <user-uuid>

    # Rewrite them and rebuild their vectors.
    python scripts/backfill_document_owners.py --owner <user-uuid> --reingest

    # Repair documents that ARE owned in the catalog but whose vectors are not,
    # so they list but answer nothing. Takes each owner from its own entry.
    python scripts/backfill_document_owners.py --repair-vectors --dry-run
    python scripts/backfill_document_owners.py --repair-vectors

Already-owned entries are never touched, so the script is safe to re-run and
cannot transfer one user's documents to another.
"""

import argparse
import asyncio
import json
import logging
import sys
import uuid
from pathlib import Path

# Import the application package when run as a plain script from anywhere.
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.document_catalog_service import (  # noqa: E402
    CATALOG_SUFFIX,
    DocumentCatalogService,
)

# Mirrors ``Caller.owner_key`` in app/api/dependencies.py, which namespaces a
# guest's session id so it cannot collide with an account UUID.
GUEST_OWNER_PREFIX = "guest:"

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("backfill")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--owner",
        help=(
            "The owner to adopt unowned documents into: an account UUID, or a "
            "'guest:<token>' key. Required unless --repair-vectors is used, "
            "which takes each document's owner from its own catalog entry."
        ),
    )
    parser.add_argument(
        "--catalog-dir",
        type=Path,
        default=BACKEND_DIR / "app" / "uploads",
        help="Directory holding the catalog sidecars (default: app/uploads).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would change without writing anything.",
    )
    parser.add_argument(
        "--reingest",
        action="store_true",
        help=(
            "Also rebuild each adopted document's vectors, so it becomes "
            "answerable. Requires the embedding model and vector store."
        ),
    )
    parser.add_argument(
        "--repair-vectors",
        action="store_true",
        help=(
            "Repair documents whose catalog entry records an owner but whose "
            "vectors do not, so they list but answer nothing. Implies a "
            "re-ingest of each affected document."
        ),
    )
    return parser.parse_args()


def unowned_entries(catalog_dir: Path) -> list[tuple[Path, dict]]:
    """Return every readable catalog file that records no owner.

    A corrupt file is reported and skipped rather than aborting the run: one
    damaged sidecar must not block adopting the rest.
    """
    found = []

    for path in sorted(catalog_dir.glob(f"*{CATALOG_SUFFIX}")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("skipped unreadable entry | path=%s | reason=%s", path.name, exc)
            continue

        if data.get("owner_id") is None:
            found.append((path, data))

    return found


async def entries_with_unowned_vectors(catalog_dir: Path) -> list[tuple[Path, dict]]:
    """Return owned catalog entries whose vectors carry no ``owner_id``.

    Distinct from :func:`unowned_entries`, which finds the opposite shape. A
    document uploaded while the endpoint failed to forward the owner to the
    ingestion pipeline has an owner in its catalog entry and none in its
    vector metadata, so it lists normally and answers nothing. Selecting on
    the catalog alone never sees it.

    Detected by asking the store itself: a document whose owner-filtered query
    returns nothing while its unfiltered query returns chunks has stale
    vectors. That reflects what the retrieval path actually does, rather than
    trusting a flag the catalog does not record.
    """
    from app.rag.embedding_service import EmbeddingService
    from app.rag.vector_store import PineconeVectorStore

    vector_store = PineconeVectorStore()
    # The vector is irrelevant to a metadata-filtered existence check; only the
    # dimension has to match, so one throwaway embedding serves every probe.
    probe = await EmbeddingService().generate_query_embedding("document")

    stale = []

    for path in sorted(catalog_dir.glob(f"*{CATALOG_SUFFIX}")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("skipped unreadable entry | path=%s | reason=%s", path.name, exc)
            continue

        owner_id = data.get("owner_id")
        document_id = data.get("document_id")
        if owner_id is None or not document_id:
            continue

        document_filter = {"document_id": {"$eq": document_id}}
        try:
            present = await vector_store.query(
                query_embedding=probe, top_k=1, filter=document_filter
            )
            owned = await vector_store.query(
                query_embedding=probe,
                top_k=1,
                filter={**document_filter, "owner_id": {"$eq": owner_id}},
            )
        except Exception as exc:
            logger.warning(
                "skipped entry | document_id=%s | reason=vector store query failed: %s",
                document_id,
                exc,
            )
            continue

        # No vectors at all is a different problem (never ingested, or deleted)
        # and re-ingesting here would silently paper over it.
        if present and not owned:
            stale.append((path, data))

    return stale


def adopt(path: Path, data: dict, owner_id: str) -> None:
    """Write ``owner_id`` into one catalog entry, atomically."""
    data["owner_id"] = owner_id
    temp_path = path.with_suffix(".tmp")
    temp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temp_path.replace(path)


async def reingest(document_id: str, source: str, owner_id: str, uploads_dir: Path) -> bool:
    """Rebuild one document's vectors so they carry the owner.

    Returns True on success. Imported lazily so the catalog-only mode never
    needs the embedding model or vector-store credentials.
    """
    from app.rag.embedding_service import EmbeddingService
    from app.rag.ingestion_service import IngestionService
    from app.rag.text_chunker import TextChunker
    from app.rag.vector_store import PineconeVectorStore
    from app.services.pdf_loader import PDFLoader

    stored = [
        path
        for path in uploads_dir.glob(f"{document_id}.*")
        if path.suffix != CATALOG_SUFFIX
    ]
    if not stored:
        logger.error("no stored file for document | document_id=%s", document_id)
        return False

    service = IngestionService(
        pdf_loader=PDFLoader(),
        text_chunker=TextChunker(),
        embedding_service=EmbeddingService(),
        vector_store=PineconeVectorStore(),
    )

    try:
        await service.ingest(
            file_path=str(stored[0]),
            document_id=document_id,
            source=source,
            owner_id=owner_id,
        )
    except Exception as exc:
        logger.error("reingest failed | document_id=%s | reason=%s", document_id, exc)
        return False

    return True


async def repair_vectors(catalog_dir: Path, dry_run: bool) -> int:
    """Rebuild the vectors of documents whose catalog owner never reached them.

    Each document is re-ingested under the owner its own catalog entry already
    records, so this never moves a document between accounts and needs no
    ``--owner``. Re-ingesting replaces the document's vectors, so running it
    twice is harmless.
    """
    stale = await entries_with_unowned_vectors(catalog_dir)
    if not stale:
        logger.info("nothing to do | every document's vectors record their owner")
        return 0

    logger.info("found %d document(s) whose vectors carry no owner", len(stale))
    for _, data in stale:
        logger.info(
            "  %s (%s) -> owner=%s",
            data.get("document_id"),
            data.get("filename"),
            data.get("owner_id"),
        )

    if dry_run:
        logger.info("dry run | no files or vectors were modified")
        return 0

    rebuilt = 0
    for _, data in stale:
        document_id = data.get("document_id")
        source = data.get("filename") or document_id
        if await reingest(document_id, source, data["owner_id"], catalog_dir):
            rebuilt += 1
            logger.info("repaired | document_id=%s", document_id)

    logger.info("done | repaired=%d/%d", rebuilt, len(stale))
    return 0 if rebuilt == len(stale) else 1


async def main() -> int:
    args = parse_args()

    catalog_dir: Path = args.catalog_dir
    if not catalog_dir.is_dir():
        logger.error("catalog directory does not exist: %s", catalog_dir)
        return 2

    # Dispatched before --owner is validated: repair mode reads each owner from
    # the catalog entry it repairs and takes no --owner at all.
    if args.repair_vectors:
        return await repair_vectors(catalog_dir, args.dry_run)

    if args.owner is None:
        logger.error("--owner is required unless --repair-vectors is used")
        return 2

    # A guest's owner key is ``guest:<token>``, not a UUID, so guest-owned
    # documents could not be adopted if a UUID were still required. Account
    # ids are still normalised through UUID() so a mistyped one is caught.
    if args.owner.startswith(GUEST_OWNER_PREFIX):
        owner_id = args.owner
    else:
        try:
            owner_id = str(uuid.UUID(args.owner))
        except ValueError:
            logger.error(
                "--owner must be an account UUID or a %s<token> key, got %r",
                GUEST_OWNER_PREFIX,
                args.owner,
            )
            return 2

    pending = unowned_entries(catalog_dir)
    if not pending:
        logger.info("nothing to do | every catalog entry already records an owner")
        return 0

    logger.info("found %d unowned document(s) | owner=%s", len(pending), owner_id)
    for _, data in pending:
        logger.info("  %s (%s)", data.get("document_id"), data.get("filename"))

    if args.dry_run:
        logger.info("dry run | no files were modified")
        if not args.reingest:
            logger.info("note: without --reingest these documents stay unanswerable")
        return 0

    adopted = 0
    for path, data in pending:
        adopt(path, data, owner_id)
        adopted += 1

    logger.info("catalog updated | adopted=%d", adopted)

    if not args.reingest:
        logger.warning(
            "vectors still carry no owner, so these documents will list but not "
            "answer questions. Re-run with --reingest to rebuild them."
        )
        return 0

    rebuilt = 0
    for _, data in pending:
        document_id = data.get("document_id")
        source = data.get("filename") or document_id
        if await reingest(document_id, source, owner_id, catalog_dir):
            rebuilt += 1
            logger.info("reingested | document_id=%s", document_id)

    logger.info("done | adopted=%d | reingested=%d/%d", adopted, rebuilt, len(pending))
    return 0 if rebuilt == len(pending) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
