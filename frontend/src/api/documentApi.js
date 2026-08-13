/**
 * Document API service layer.
 *
 * Covers listing the persisted catalog and uploading a new document. Backend
 * payloads are mapped into the shared document model (`src/data/documents.js`)
 * before leaving this module, so components never see snake_case API shapes.
 */

import { apiClient, createErrorTranslator, isCancellation } from './client'
import { documentFromCatalogEntry } from '../data/documents'

export const DOCUMENTS_ENDPOINT = '/api/v1/documents'

/** Built per document id; the backend derives the questions from its content. */
export const suggestionsEndpoint = (documentId) =>
  `${DOCUMENTS_ENDPOINT}/${encodeURIComponent(documentId)}/suggestions`
export const UPLOAD_ENDPOINT = '/api/v1/documents/upload'

/** Listing reads a small directory of JSON files, so it should be quick. */
const LIST_TIMEOUT_MS = 15_000

/**
 * Suggestions cost one embedding query plus one LLM call on a cold document,
 * which on a local model is slow — but they are only a welcome-screen
 * convenience, so this stays well under the chat timeout. Giving up early
 * simply shows the generic prompts.
 */
const SUGGESTIONS_TIMEOUT_MS = 45_000

/**
 * Ingestion runs synchronously inside the request — extraction, chunking,
 * embedding and the Pinecone upsert all happen before it returns — so this is
 * far more generous than the chat timeout.
 */
const UPLOAD_TIMEOUT_MS = 300_000

const toUploadError = createErrorTranslator(
  {
    400: 'That file could not be uploaded. Please check that the file is valid.',
    413: 'The selected file is too large.',
    415: 'That file type is not supported. Try PDF, Word, Excel, PowerPoint, or a text file.',
    422: 'The selected file could not be processed.',
    429: 'Too many requests. Please try again shortly.',
    500: 'Something went wrong while processing the document.',
    502: 'The document service is temporarily unavailable.',
    503: 'The document service is currently unavailable.',
  },
  {
    fallback: 'Unable to upload the document. Please try again.',
    network: 'Unable to connect to the server.',
    timeout:
      'The document took too long to process. It may still be processing on the server.',
  },
)

const toListError = createErrorTranslator(
  {
    429: 'Too many requests. Please try again shortly.',
    500: 'The server could not read your document list.',
    502: 'The document service is temporarily unavailable.',
    503: 'The document service is currently unavailable.',
  },
  {
    fallback: 'Unable to load your documents.',
    network: 'Unable to connect to the server.',
    timeout: 'Loading your documents took too long.',
  },
)

/**
 * List every document persisted in the backend catalog, newest first.
 *
 * @param {object}      [options]
 * @param {AbortSignal} [options.signal]
 * @returns {Promise<Array<import('../data/documents').DocumentSummary>>}
 * @throws {import('./client').ApiError}
 */
export async function getDocuments({ signal } = {}) {
  try {
    const { data } = await apiClient.get(DOCUMENTS_ENDPOINT, {
      signal,
      timeout: LIST_TIMEOUT_MS,
    })

    return Array.isArray(data) ? data.map(documentFromCatalogEntry) : []
  } catch (error) {
    if (isCancellation(error)) throw error
    throw toListError(error)
  }
}

/**
 * Upload and ingest a single document.
 *
 * `Content-Type` is deliberately left unset so the browser adds the multipart
 * boundary itself.
 *
 * @param {File}         file
 * @param {object}      [options]
 * @param {AbortSignal} [options.signal]
 * @returns {Promise<object>} The raw `IngestionResult` body from the backend.
 * @throws {import('./client').ApiError}
 */
export async function uploadDocument(file, { signal } = {}) {
  const formData = new FormData()
  formData.append('file', file)

  try {
    const response = await apiClient.post(UPLOAD_ENDPOINT, formData, {
      signal,
      timeout: UPLOAD_TIMEOUT_MS,
    })

    // The guest allowance rides in headers, so the body stays exactly the
    // `IngestionResult` both tiers receive.
    const remaining = Number(response?.headers?.['x-guest-uploads-remaining'])
    return {
      ...response.data,
      guestLimits: Number.isFinite(remaining)
        ? { uploadsRemaining: remaining }
        : null,
    }
  } catch (error) {
    if (isCancellation(error)) throw error
    throw toUploadError(error)
  }
}

/**
 * Fetch opening questions grounded in one document's own content.
 *
 * Failure is not exceptional here: the caller falls back to generic prompts, so
 * every error — including an unreachable model — resolves to an empty list
 * rather than throwing. Cancellation still propagates, so a document switch can
 * abandon the request without being mistaken for an empty result.
 *
 * @param {string}       documentId
 * @param {object}      [options]
 * @param {AbortSignal} [options.signal]
 * @returns {Promise<string[]>} Suggested questions, or an empty array.
 */
export async function getDocumentSuggestions(documentId, { signal } = {}) {
  try {
    const { data } = await apiClient.get(suggestionsEndpoint(documentId), {
      signal,
      timeout: SUGGESTIONS_TIMEOUT_MS,
    })

    // Only strings the backend actually sent; nothing is synthesised here.
    return Array.isArray(data?.suggestions)
      ? data.suggestions.filter(
          (question) => typeof question === 'string' && question.trim(),
        )
      : []
  } catch (error) {
    if (isCancellation(error)) throw error
    return []
  }
}
