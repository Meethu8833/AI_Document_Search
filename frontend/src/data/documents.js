/**
 * The document model the whole UI speaks.
 *
 * Every document reaching a component — seeded or freshly uploaded — is built
 * here, so a future `GET /api/v1/documents` only has to map its payload through
 * `createDocument` for the sidebar and chat to keep working unchanged.
 */

/**
 * @typedef {object} DocumentStats
 * @property {number|null} pageCount
 * @property {number|null} chunkCount
 * @property {number|null} vectorCount
 * @property {number|null} durationMs
 * @property {string|null} embeddingModel
 */

/**
 * @typedef {object} DocumentSummary
 * @property {string}              id            Sent to the chat API as `document_id`.
 * @property {string}              filename      Display name.
 * @property {'known'|'uploaded'|'catalog'} origin Seeded locally, uploaded this
 *   session, or loaded from the backend catalog.
 * @property {boolean}             isPlaceholder True when the document is not really indexed.
 * @property {string|null}         status        Ingestion status reported by the backend.
 * @property {string|null}         createdAt     ISO 8601 ingestion timestamp, when known.
 * @property {DocumentStats|null}  stats         Real backend numbers, never synthesised.
 */

const toNumber = (value) => (typeof value === 'number' ? value : null)

/**
 * Normalise any document source into the shape the UI renders.
 *
 * @returns {DocumentSummary}
 */
export function createDocument({
  id,
  filename,
  origin = 'known',
  isPlaceholder = false,
  status = null,
  createdAt = null,
  stats = null,
}) {
  return { id, filename, origin, isPlaceholder, status, createdAt, stats }
}

/**
 * Shared mapping for the two backend payloads that describe an ingested
 * document: the upload response and a catalog entry. They carry the same
 * ingestion fields, and the catalog adds `created_at`.
 *
 * Only the fields the UI shows are kept; the rest is dropped rather than parked
 * in state.
 *
 * @param {object} payload
 * @param {'uploaded'|'catalog'} origin
 * @returns {DocumentSummary}
 */
function documentFromIngestionPayload(payload, origin) {
  return createDocument({
    id: payload.document_id,
    filename: payload.filename,
    origin,
    isPlaceholder: false,
    status: payload.status ?? null,
    createdAt: payload.created_at ?? null,
    stats: {
      pageCount: toNumber(payload.page_count),
      chunkCount: toNumber(payload.chunk_count),
      vectorCount: toNumber(payload.vector_count),
      durationMs: toNumber(payload.duration_ms),
      embeddingModel: payload.embedding_model ?? null,
    },
  })
}

/**
 * Map a successful `POST /api/v1/documents/upload` body onto a document.
 *
 * @param {object} response Backend `IngestionResult`.
 * @returns {DocumentSummary}
 */
export function documentFromUploadResponse(response) {
  return documentFromIngestionPayload(response, 'uploaded')
}

/**
 * Map one `GET /api/v1/documents` entry onto a document.
 *
 * @param {object} entry Backend `DocumentCatalogEntry`.
 * @returns {DocumentSummary}
 */
export function documentFromCatalogEntry(entry) {
  return documentFromIngestionPayload(entry, 'catalog')
}

/**
 * Combine two document lists, letting `primary` win on conflicts.
 *
 * Identity is the backend document id, never the filename: re-uploading an
 * identical PDF yields a new id and must stay a separate document.
 *
 * @param {DocumentSummary[]} primary  Authoritative entries, kept in order.
 * @param {DocumentSummary[]} fallback Entries appended only if not already present.
 * @returns {DocumentSummary[]}
 */
export function mergeDocuments(primary, fallback) {
  const claimed = new Set(primary.map((document) => document.id))
  return [...primary, ...fallback.filter((document) => !claimed.has(document.id))]
}

/**
 * Insert a document, or replace the existing entry with the same id.
 *
 * Identity is the backend document id — never the filename, since two distinct
 * documents may legitimately share one.
 *
 * @param {DocumentSummary[]} documents
 * @param {DocumentSummary}   document
 * @returns {DocumentSummary[]}
 */
export function upsertDocument(documents, document) {
  const index = documents.findIndex((entry) => entry.id === document.id)
  if (index === -1) return [...documents, document]

  const next = [...documents]
  next[index] = { ...next[index], ...document }
  return next
}
