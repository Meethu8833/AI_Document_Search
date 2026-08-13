/**
 * Authentication API service layer.
 *
 * Mirrors `chatApi` and `documentApi`: it reuses the shared axios instance and
 * the shared error translator, so base URL, cancellation and error copy stay in
 * one place.
 *
 * Passwords are sent to these endpoints and nowhere else, and are never stored,
 * logged or echoed back by this module.
 *
 * The token is not handled here at all: `client.js` attaches it to outgoing
 * requests from storage, and clears it when the backend rejects it. This module
 * only reports what the token *is* — `login` returns it for the provider to
 * persist, and every other call simply relies on the interceptor.
 */

import { apiClient, createErrorTranslator, isCancellation } from './client'

export const REGISTER_ENDPOINT = '/api/v1/auth/register'
export const LOGIN_ENDPOINT = '/api/v1/auth/login'
export const ME_ENDPOINT = '/api/v1/auth/me'

/** Argon2id is deliberately slow, but a request should still not hang. */
const REQUEST_TIMEOUT_MS = 30_000

const toRegisterError = createErrorTranslator(
  {
    409: 'An account with this email already exists.',
    422: 'Please enter a valid email and a password of at least 8 characters.',
    429: 'Too many requests. Please try again shortly.',
    500: 'Something went wrong while creating your account.',
  },
  {
    fallback: 'Unable to create your account. Please try again.',
    network: 'Unable to connect to the server.',
    timeout: 'Creating your account took too long. Please try again.',
  },
)

const toLoginError = createErrorTranslator(
  {
    // Matches the backend deliberately: one message for a wrong password and
    // for an address that has no account, so the UI cannot be used to work out
    // which addresses are registered.
    401: 'Incorrect email or password.',
    422: 'Please enter a valid email and password.',
    429: 'Too many requests. Please try again shortly.',
    500: 'Something went wrong while signing you in.',
  },
  {
    fallback: 'Unable to sign in. Please try again.',
    network: 'Unable to connect to the server.',
    timeout: 'Signing in took too long. Please try again.',
  },
)

const toCurrentUserError = createErrorTranslator(
  {
    401: 'Your session is no longer valid. Please sign in again.',
    429: 'Too many requests. Please try again shortly.',
    500: 'Something went wrong while loading your account.',
  },
  {
    fallback: 'Unable to load your account.',
    network: 'Unable to connect to the server.',
    timeout: 'Loading your account took too long.',
  },
)

/**
 * Keep only the user fields the UI renders.
 *
 * The backend never sends a password hash; mapping explicitly means that stays
 * true even if the response ever grows fields.
 *
 * @param {object} user Raw `UserRead` body.
 */
function normalizeUser(user) {
  return {
    id: user?.id ?? null,
    email: user?.email ?? '',
    isActive: user?.is_active ?? false,
  }
}

/**
 * Create an account.
 *
 * Registration does not sign the user in — the backend returns the account, not
 * a token. The caller logs in afterwards if that is what it wants.
 *
 * @param {object}       args
 * @param {string}       args.email
 * @param {string}       args.password
 * @param {AbortSignal} [args.signal]
 * @returns {Promise<{ id: string, email: string, isActive: boolean }>}
 * @throws {import('./client').ApiError}
 */
export async function register({ email, password, signal }) {
  try {
    const { data } = await apiClient.post(
      REGISTER_ENDPOINT,
      { email, password },
      { signal, timeout: REQUEST_TIMEOUT_MS },
    )
    return normalizeUser(data)
  } catch (error) {
    if (isCancellation(error)) throw error
    throw toRegisterError(error)
  }
}

/**
 * Exchange credentials for an access token.
 *
 * @param {object}       args
 * @param {string}       args.email
 * @param {string}       args.password
 * @param {AbortSignal} [args.signal]
 * @returns {Promise<{ accessToken: string, user: object|null }>}
 * @throws {import('./client').ApiError}
 */
export async function login({ email, password, signal }) {
  try {
    const { data } = await apiClient.post(
      LOGIN_ENDPOINT,
      { email, password },
      { signal, timeout: REQUEST_TIMEOUT_MS },
    )

    // The account is optional: this backend sends it alongside the token, but
    // the contract only guarantees the token, so a missing user is not an
    // error — the provider confirms the session against /auth/me regardless.
    return {
      accessToken: typeof data?.access_token === 'string' ? data.access_token.trim() : '',
      user: data?.user ? normalizeUser(data.user) : null,
    }
  } catch (error) {
    if (isCancellation(error)) throw error
    throw toLoginError(error)
  }
}

/**
 * Read the account the token belongs to.
 *
 * The token is the whole request: no user id or email is sent, because the
 * backend derives the identity from the token's signature and would ignore them
 * anyway. The header itself is added by the shared request interceptor, so this
 * is also the check that the stored token still authenticates.
 *
 * @param {object}      [options]
 * @param {AbortSignal} [options.signal]
 * @returns {Promise<{ id: string, email: string, isActive: boolean }>}
 * @throws {import('./client').ApiError}
 */
export async function getCurrentUser({ signal } = {}) {
  try {
    const { data } = await apiClient.get(ME_ENDPOINT, {
      signal,
      timeout: REQUEST_TIMEOUT_MS,
    })
    return normalizeUser(data)
  } catch (error) {
    if (isCancellation(error)) throw error
    throw toCurrentUserError(error)
  }
}
