/**
 * Chat API service layer.
 *
 * Components never call the network directly; they go through here so that
 * transport details and error copy stay in one place.
 */

import {
  apiClient,
  createErrorTranslator,
  isCancellation,
} from './client'

export const CHAT_ENDPOINT = '/api/v1/chat'

/** Retrieval parameters the UI does not expose yet. */
const DEFAULT_CHAT_PARAMS = {
  top_k: 5,
  min_score: 0,
  filters: {},
  max_context_characters: 12000,
}

/**
 * Prior turns sent with each question so follow-ups can refer back.
 *
 * The server trims to its own window as well; this bound just keeps the request
 * body from growing without limit over a long thread.
 */
const MAX_HISTORY_MESSAGES = 8

/**
 * Reduce a rendered thread to the role/content pairs the API accepts.
 *
 * Only completed turns qualify: a message still streaming, or one that failed,
 * carries no text worth replaying. The tail is taken because a follow-up refers
 * to what was said most recently.
 */
function toHistoryPayload(messages) {
  if (!Array.isArray(messages)) return []

  return messages
    .filter(
      (message) =>
        (message?.role === 'user' || message?.role === 'assistant') &&
        typeof message.content === 'string' &&
        message.content.trim() !== '',
    )
    .slice(-MAX_HISTORY_MESSAGES)
    .map((message) => ({ role: message.role, content: message.content }))
}

const REQUEST_TIMEOUT_MS = 120_000

const toChatError = createErrorTranslator(
  {
    400: 'That question could not be processed. Please rephrase it and try again.',
    404: 'The requested document could not be found.',
    422: 'That question could not be processed. Please rephrase it and try again.',
    429: 'Too many requests. Please try again shortly.',
    500: 'Something went wrong while generating the answer.',
    502: 'Unable to connect to the AI provider.',
    503: 'AI service is currently unavailable.',
  },
  {
    fallback: 'Something went wrong while generating the answer.',
    network: 'Unable to connect to the server.',
    timeout: 'The answer took too long to generate. Please try again.',
  },
)

/**
 * Read the guest allowance the server reported alongside the answer.
 *
 * Absent for a signed-in user, whose requests are not metered, in which case
 * this yields `null` and the caller leaves the guest state untouched.
 */
function readGuestLimits(response) {
  const remaining = Number(response?.headers?.['x-guest-questions-remaining'])
  if (!Number.isFinite(remaining)) return null

  const limit = Number(response?.headers?.['x-guest-questions-limit'])

  return {
    questionsRemaining: remaining,
    ...(Number.isFinite(limit) ? { questionsLimit: limit } : {}),
  }
}


/** Keep only the source fields the UI renders, in camelCase. */
function normalizeSource(source, index) {
  return {
    id: source?.chunk_id ?? `source-${index}`,
    source: source?.source ?? null,
    page: typeof source?.page === 'number' ? source.page : null,
    score: typeof source?.score === 'number' ? source.score : null,
  }
}

/**
 * Ask a question about a document.
 *
 * @param {object}        args
 * @param {string}        args.question   Non-empty user question.
 * @param {string|null}   args.documentId Document to ground the answer in.
 * @param {Array<object>} [args.history]  Earlier turns of this thread, oldest
 *                                        first, excluding the current question.
 * @param {AbortSignal}  [args.signal]    Cancels an in-flight request.
 * @returns {Promise<{ answer: string, sources: Array<object> }>}
 * @throws {import('./client').ApiError}
 */
export async function sendChatMessage({ question, documentId, history, signal }) {
  try {
    const response = await apiClient.post(
      CHAT_ENDPOINT,
      {
        question,
        document_id: documentId ?? null,
        history: toHistoryPayload(history),
        ...DEFAULT_CHAT_PARAMS,
      },
      {
        signal,
        timeout: REQUEST_TIMEOUT_MS,
        headers: { 'Content-Type': 'application/json' },
      },
    )
    const { data } = response

    return {
      answer: typeof data?.answer === 'string' ? data.answer : '',
      sources: Array.isArray(data?.sources)
        ? data.sources.map(normalizeSource)
        : [],
      // Present only for guests. Read from the response rather than decremented
      // locally, so the figure on screen is the server's count and not the
      // client's guess at it.
      guestLimits: readGuestLimits(response),
    }
  } catch (error) {
    if (isCancellation(error)) throw error
    throw toChatError(error)
  }
}
