/**
 * Guest session API service layer.
 *
 * The free tier's allowance is held server-side, so this module never computes
 * a count of its own: it starts a session, reads back what the server says
 * remains, and lets the components render that. A number kept only in the
 * browser could be edited; this one cannot.
 */

import { apiClient, createErrorTranslator, isCancellation } from './client'

export const GUEST_SESSION_ENDPOINT = '/api/v1/guest/session'

/** Starting a session is a single cheap write; it should not hang the app. */
const SESSION_TIMEOUT_MS = 15_000

const toGuestError = createErrorTranslator(
  {
    429: 'Too many requests. Please try again shortly.',
    500: 'Could not start a guest session.',
    502: 'The service is temporarily unavailable.',
    503: 'The service is currently unavailable.',
  },
  {
    fallback: 'Could not start a guest session.',
    network: 'Unable to connect to the server.',
    timeout: 'Starting a guest session took too long.',
  },
)

/** Map the server's snake_case allowance onto the shape components use. */
export function limitsFromResponse(data) {
  return {
    questionsLimit: data?.questions_limit ?? 0,
    questionsUsed: data?.questions_used ?? 0,
    questionsRemaining: data?.questions_remaining ?? 0,
    uploadsLimit: data?.uploads_limit ?? 0,
    uploadsUsed: data?.uploads_used ?? 0,
    uploadsRemaining: data?.uploads_remaining ?? 0,
    allowedExtensions: Array.isArray(data?.allowed_extensions)
      ? data.allowed_extensions
      : [],
  }
}

/**
 * Start a guest session and return its id alongside the starting allowance.
 *
 * @param {object}      [options]
 * @param {AbortSignal} [options.signal]
 * @returns {Promise<{ guestId: string, limits: object }>}
 * @throws {import('./client').ApiError}
 */
export async function startGuestSession({ signal } = {}) {
  try {
    const { data } = await apiClient.post(GUEST_SESSION_ENDPOINT, null, {
      signal,
      timeout: SESSION_TIMEOUT_MS,
    })

    return { guestId: data?.guest_id ?? null, limits: limitsFromResponse(data) }
  } catch (error) {
    if (isCancellation(error)) throw error
    throw toGuestError(error)
  }
}
