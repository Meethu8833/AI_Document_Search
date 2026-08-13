"""Service responsible for persisting document metadata produced by ingestion.

The project has no application database. Successful ingestion already produces a
complete IngestionResult, which was previously returned to the caller and then
discarded, leaving no way to enumerate documents after the process restarts.

This service records that result as one JSON sidecar per document, written
alongside the stored PDF:

    app/uploads/{document_id}.pdf     the uploaded file
    app/uploads/{document_id}.json    its catalog entry

One file per document (rather than a single shared catalog) means concurrent
uploads never contend for the same file, so no locking is required.
"""

import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from app.schemas.document import DocumentCatalogEntry, IngestionResult
from app.utils.exceptions import (
    DocumentCatalogCorruptError,
    DocumentCatalogError,
    DocumentCatalogNotFoundError,
    DocumentCatalogWriteError,
)

logger = logging.getLogger(__name__)

# Sidecar extension, kept distinct from the ".pdf" written by UploadService.
CATALOG_SUFFIX = ".json"


class DocumentCatalogService:
    """Reads and writes per-document catalog entries on the local filesystem."""

    def __init__(self, catalog_dir: Path | None = None):
        """Initialize the service with the directory holding catalog entries.

        Args:
            catalog_dir: Optional custom path. Defaults to app/uploads/, the same
                directory UploadService writes PDFs into, so a document and its
                metadata stay together.
        """
        if catalog_dir is None:
            # Resolve directory to backend/app/uploads/ relative to this file
            self.catalog_dir = Path(__file__).resolve().parent.parent / "uploads"
        else:
            self.catalog_dir = catalog_dir

        # Ensure catalog directory exists
        self.catalog_dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, document_id: str) -> Path:
        """Return the catalog file path for a document ID.

        Args:
            document_id: Canonical UUID string representing the document.

        Returns:
            Path: Location of the document's catalog entry.

        Raises:
            DocumentCatalogError: If the ID could escape the catalog directory.
        """
        # IDs are server-generated UUIDs today, but this method will also be
        # reached from client-supplied values once documents can be fetched by
        # ID, so the path is never built from an unchecked string.
        if (
            not document_id
            or document_id in {".", ".."}
            or os.path.sep in document_id
            or (os.path.altsep and os.path.altsep in document_id)
        ):
            raise DocumentCatalogError(f"Invalid document ID for catalog path: {document_id!r}")

        return self.catalog_dir / f"{document_id}{CATALOG_SUFFIX}"

    def save(self, ingestion_result: IngestionResult, owner_id: str | None = None) -> Path:
        """Persist a successful ingestion result as a catalog entry.

        The entry is written to a temporary file in the catalog directory and
        then atomically moved into place, so an interrupted process can never
        leave a half-written JSON file behind for a reader to trip over.

        Args:
            ingestion_result: The completed result returned by IngestionService.
            owner_id: Who uploaded the document, from ``Caller.owner_key``.
                Defaults to None, which records the document as belonging to
                nobody — readable by no one rather than by everyone.

        Returns:
            Path: The catalog file that was written.

        Raises:
            DocumentCatalogWriteError: If the entry could not be written.
        """
        document_id = ingestion_result.document_id

        try:
            entry = DocumentCatalogEntry(
                **ingestion_result.model_dump(),
                created_at=datetime.now(timezone.utc),
                owner_id=owner_id,
            )
            target_path = self.path_for(document_id)
            payload = json.dumps(entry.model_dump(mode="json"), indent=2)
        except DocumentCatalogError:
            raise
        except Exception as exc:
            logger.error(
                "catalog_write_failed | document_id=%s | stage=serialize | reason=%s",
                document_id,
                str(exc),
            )
            raise DocumentCatalogWriteError(
                f"Failed to build catalog entry for document {document_id}: {str(exc)}"
            ) from exc

        temp_path = None
        try:
            # Same directory as the target, so os.replace stays a rename within
            # one filesystem and is therefore atomic.
            handle, temp_name = tempfile.mkstemp(
                dir=self.catalog_dir,
                prefix=f".{document_id}.",
                suffix=".tmp",
            )
            temp_path = Path(temp_name)
            with os.fdopen(handle, "w", encoding="utf-8") as buffer:
                buffer.write(payload)
                buffer.flush()
                os.fsync(buffer.fileno())

            os.replace(temp_path, target_path)
            temp_path = None
        except Exception as exc:
            logger.error(
                "catalog_write_failed | document_id=%s | stage=write | reason=%s",
                document_id,
                str(exc),
            )
            raise DocumentCatalogWriteError(
                f"Failed to write catalog entry for document {document_id}: {str(exc)}"
            ) from exc
        finally:
            # Remove the temporary file if it never made it into place.
            if temp_path is not None and temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    logger.warning(
                        "catalog_temp_cleanup_failed | document_id=%s | path=%s",
                        document_id,
                        temp_path,
                    )

        logger.info(
            "catalog_write_completed | document_id=%s | filename=%s | owner_id=%s | path=%s",
            document_id,
            entry.filename,
            entry.owner_id or "none",
            target_path.name,
        )
        return target_path

    def read(self, document_id: str) -> DocumentCatalogEntry:
        """Load a single catalog entry.

        Args:
            document_id: Canonical UUID string representing the document.

        Returns:
            DocumentCatalogEntry: The persisted metadata.

        Raises:
            DocumentCatalogNotFoundError: If no entry exists for the ID.
            DocumentCatalogCorruptError: If the entry is unreadable or invalid.
            DocumentCatalogError: If the ID is not a valid catalog identifier.
        """
        path = self.path_for(document_id)

        if not path.is_file():
            raise DocumentCatalogNotFoundError(
                f"No catalog entry found for document {document_id}."
            )

        return self._load(path)

    def list_all(self) -> list[DocumentCatalogEntry]:
        """Load every readable catalog entry, newest first.

        A corrupt entry is logged and skipped rather than failing the whole
        listing: one damaged file must not hide every other document. Skipped
        entries are never substituted with partial or placeholder metadata.

        Returns:
            list[DocumentCatalogEntry]: Valid entries, ordered by created_at descending.
        """
        entries: list[DocumentCatalogEntry] = []

        for path in sorted(self.catalog_dir.glob(f"*{CATALOG_SUFFIX}")):
            try:
                entries.append(self._load(path))
            except DocumentCatalogCorruptError as exc:
                logger.warning(
                    "catalog_entry_skipped | path=%s | reason=%s",
                    path.name,
                    exc.message,
                )

        entries.sort(key=lambda entry: entry.created_at, reverse=True)
        return entries

    def _load(self, path: Path) -> DocumentCatalogEntry:
        """Read and validate one catalog file.

        Raises:
            DocumentCatalogCorruptError: If the file cannot be read, is not
                valid JSON, or does not satisfy the catalog schema.
        """
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise DocumentCatalogCorruptError(
                f"Catalog entry {path.name} could not be read: {str(exc)}"
            ) from exc

        try:
            return DocumentCatalogEntry.model_validate(json.loads(raw))
        except Exception as exc:
            raise DocumentCatalogCorruptError(
                f"Catalog entry {path.name} is not a valid document record: {str(exc)}"
            ) from exc
