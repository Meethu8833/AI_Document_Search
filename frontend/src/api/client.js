/**
 * Shared HTTP configuration for every backend call.
 *
 * One axios instance and one error-translation helper live here so the feature
 * modules (`chatApi`, `documentApi`) stay thin and cannot drift apart on base
 * URL, timeouts or error handling.
 */

import axios from 'axios'
import { clearAccessToken, loadAccessToken } from '../utils/authStorage'
import { loadGuestId } from '../utils/guestStorage'

const RAW_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? ''

/**
 * The API has no CORS middleware, so during development requests are sent to
 * this origin and the Vite dev server proxies `/api` to the backend (see
 * `vite.config.js`). A production build calls `VITE_API_BASE_URL` directly.
 */
export const API_BASE_URL = import.meta.env.DEV
  ? ''
  : RAW_BASE_URL.replace(/\/+$/, '')

export const apiClient = axios.create({ baseURL: API_BASE_URL })

/**
 * Endpoints that establish a session rather than consume one.
 *
 * They are exchanging credentials for a token, so a token already on the
 * instance is at best redundant and at worst actively wrong: a stale token left
 * over from an expired session must not ride along on a sign-in attempt. They
 * are also excluded from the 401 handler below — a rejected sign-in is the
 * form's error to render, not a reason to tear down a session that, by
 * definition, does not exist yet.
 */
const UNAUTHENTICATED_ENDPOINTS = ['/api/v1/auth/login', '/api/v1/auth/register']

const isUnauthenticatedEndpoint = (url = '') =>
  UNAUTHENTICATED_ENDPOINTS.some((endpoint) => url.startsWith(endpoint))

/**
 * Attach the stored token to authenticated requests.
 *
 * Reading storage per request rather than setting a default header once means
 * the header always reflects the current session: a sign-out in another tab, or
 * a token cleared by the 401 handler, takes effect on the very next call with
 * no state to keep in sync.
 *
 * `loadAccessToken` returns `null` rather than an empty string for a missing or
 * blank value, so a malformed token can never become a literal `Bearer ` header.
 */
apiClient.interceptors.request.use((config) => {
  if (isUnauthenticatedEndpoint(config.url ?? '')) return config

  const token = loadAccessToken()
  if (token) {
    config.headers.Authorization = `Bearer ${token}`
    return config
  }

  // No token means the caller is a guest. The id identifies which allowance the
  // server should meter this request against; it is attached only in the
  // signed-out case, so a signed-in user with a stale guest id left in storage
  // is never accidentally metered.
  const guestId = loadGuestId()
  if (guestId) {
    config.headers['X-Guest-Id'] = guestId
  }
  return config
})

/**
 * Listeners notified when the backend rejects the stored token.
 *
 * A callback registry, rather than this module importing the auth provider, is
 * what keeps the dependency one-directional: `client` knows only that *someone*
 * wants to hear about expired sessions. `AuthProvider` subscribes; nothing here
 * imports React or navigates, so there is no redirect loop to create.
 */
const unauthorizedListeners = new Set()

/**
 * Subscribe to token rejection.
 *
 * @param {Function} listener Called with no arguments after the token is cleared.
 * @returns {Function} Unsubscribes.
 */
export function onUnauthorized(listener) {
  unauthorizedListeners.add(listener)
  return () => unauthorizedListeners.delete(listener)
}

/**
 * Drop a token the backend has refused, and let the app fall back to signed
 * out.
 *
 * The token is cleared here, at the one place that learns it is dead, so no
 * later request can retry with it. There is no refresh endpoint to try, so a
 * 401 is terminal by design.
 *
 * Sign-in and registration failures are excluded: their 401 means "wrong
 * password", not "session expired".
 */
apiClient.interceptors.response.use(undefined, (error) => {
  const status = error?.response?.status ?? null
  const url = error?.config?.url ?? ''

  if (status === 401 && !isUnauthenticatedEndpoint(url)) {
    clearAccessToken()
    for (const listener of unauthorizedListeners) listener()
  }

  // Rethrow untouched: translating the failure into user-facing copy is the
  // feature module's job, and it needs the original error to do it.
  return Promise.reject(error)
})

/** An error whose message is safe to render to the user. */
export class ApiError extends Error {
  constructor(message, status = null, code = null) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    /**
     * The backend's machine-readable reason, when it sent one. Only the guest
     * tier populates this today (`guest_limit_reached`,
     * `guest_file_type_not_allowed`, `guest_session_required`), and it is what
     * the UI branches on — matching on message text would break the moment the
     * copy is reworded.
     */
    this.code = code
  }
}

/** Guest-tier reasons the UI reacts to specifically. */
export const GUEST_LIMIT_REACHED = 'guest_limit_reached'
export const GUEST_FILE_TYPE_NOT_ALLOWED = 'guest_file_type_not_allowed'
export const GUEST_SESSION_REQUIRED = 'guest_session_required'

const GUEST_CODES = new Set([
  GUEST_LIMIT_REACHED,
  GUEST_FILE_TYPE_NOT_ALLOWED,
  GUEST_SESSION_REQUIRED,
])

/**
 * Read a guest-tier reason out of a failed response.
 *
 * Only the codes above are trusted, and only from a 403. Everything else about
 * the body is still ignored, so this cannot become a channel for arbitrary
 * backend text reaching the screen.
 */
function guestCodeFrom(error) {
  if (error?.response?.status !== 403) return null

  const code = error?.response?.data?.code
  return GUEST_CODES.has(code) ? code : null
}

/**
 * Build a translator from axios failures to `ApiError`.
 *
 * Backend response bodies are never read: they can carry provider URLs, model
 * tags and stack traces, so the user only ever sees the copy defined here.
 *
 * @param {Record<number, string>} statusMessages Per-status copy.
 * @param {object}   messages
 * @param {string}   messages.fallback  Unrecognised status.
 * @param {string}   messages.network   No response at all.
 * @param {string}   messages.timeout   Request aborted by the client timeout.
 */
export function createErrorTranslator(statusMessages, messages) {
  return function toApiError(error) {
    const status = error?.response?.status ?? null

    // The guest-tier messages are the one exception to "never render backend
    // copy". They are written for the user ("Create a free account to keep
    // asking"), they carry no provider or model detail, and restating them here
    // would mean maintaining the same sentence in two repositories.
    const guestCode = guestCodeFrom(error)
    if (guestCode) {
      const message = error?.response?.data?.message
      return new ApiError(
        typeof message === 'string' && message.trim()
          ? message
          : 'Create a free account to continue.',
        status,
        guestCode,
      )
    }

    if (status) {
      return new ApiError(statusMessages[status] ?? messages.fallback, status)
    }
    if (error?.code === 'ECONNABORTED' || error?.code === 'ETIMEDOUT') {
      return new ApiError(messages.timeout)
    }
    return new ApiError(messages.network)
  }
}

/** True when the failure is a caller-initiated cancellation, not a real error. */
export const isCancellation = (error) => axios.isCancel(error)
