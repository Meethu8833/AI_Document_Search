import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ApiError, onUnauthorized } from '../api/client'
import {
  getCurrentUser,
  login as loginRequest,
  register as registerRequest,
} from '../api/authApi'
import {
  clearAccessToken,
  loadAccessToken,
  saveAccessToken,
} from '../utils/authStorage'
import { AuthContext } from './authContext'

/**
 * Owns the signed-in user and, through `authStorage`, the access token.
 *
 * The token is persisted in `localStorage`, so a reload keeps the session. What
 * is *not* persisted is the user: on every load the account is fetched fresh
 * from `/auth/me`, which makes that call the single authority on who is signed
 * in. A token that has expired, been revoked, or been hand-edited therefore
 * fails at startup rather than being trusted until some later request happens
 * to fail. Nothing is decoded from the JWT client-side.
 *
 * The password never reaches this module's state: it arrives as an argument,
 * goes to the API layer, and is gone when the call returns.
 *
 * The chat threads and the selected document keep their own `localStorage` keys
 * (`utils/chatStorage.js`) and are untouched here — signing out ends the
 * session without discarding the user's conversations.
 *
 * @param {object}          props
 * @param {React.ReactNode} props.children
 */
export default function AuthProvider({ children }) {
  const [user, setUser] = useState(null)
  /**
   * True until the token found in storage (if any) has been checked against
   * `/auth/me`. The app renders a neutral placeholder meanwhile, so a returning
   * user never sees the sign-in screen flash before being restored.
   */
  const [isRestoring, setIsRestoring] = useState(() => loadAccessToken() !== null)
  const [isSubmitting, setIsSubmitting] = useState(false)
  const [error, setError] = useState(null)

  // Abandons an in-flight sign-in when another one starts, or when the user
  // signs out mid-request, so a late response cannot resurrect a stale session.
  const abortRef = useRef(null)

  /** Forget the session in memory and in storage. */
  const clearSession = useCallback(() => {
    abortRef.current?.abort()
    abortRef.current = null

    clearAccessToken()
    setUser(null)
    setIsSubmitting(false)
  }, [])

  // Restore a persisted session once, on mount. A stored token is only a claim:
  // it is believed exactly as far as /auth/me confirms it.
  useEffect(() => {
    if (loadAccessToken() === null) return undefined

    const controller = new AbortController()
    let cancelled = false

    getCurrentUser({ signal: controller.signal })
      .then((account) => {
        if (!cancelled) setUser(account)
      })
      .catch((caught) => {
        // A rejected token has already been cleared by the response
        // interceptor; anything else (a network blip, a 500) leaves it in place
        // to be retried on the next load. Either way this is a silent fall back
        // to the sign-in screen, not an error worth showing: the user did not
        // ask for anything yet.
        if (!cancelled && caught instanceof ApiError) setUser(null)
      })
      .finally(() => {
        if (!cancelled) setIsRestoring(false)
      })

    return () => {
      cancelled = true
      controller.abort()
    }
  }, [])

  // The backend can reject the token at any point after that — an expiry part
  // way through a session, an account deactivated server-side. The interceptor
  // clears the token and says so; the app state follows it here.
  useEffect(() => onUnauthorized(() => setUser(null)), [])

  /** Start a request, cancelling whatever was already running. */
  const beginRequest = useCallback(() => {
    abortRef.current?.abort()
    const controller = new AbortController()
    abortRef.current = controller

    setError(null)
    setIsSubmitting(true)
    return controller
  }, [])

  /** Clear the in-flight flag, unless a newer request has already taken over. */
  const endRequest = useCallback((controller) => {
    if (abortRef.current === controller) {
      abortRef.current = null
      setIsSubmitting(false)
    }
  }, [])

  const login = useCallback(
    async ({ email, password }) => {
      const controller = beginRequest()

      try {
        const { accessToken } = await loginRequest({
          email,
          password,
          signal: controller.signal,
        })

        if (!accessToken) {
          setError('Unable to sign in. Please try again.')
          return false
        }

        // Store before confirming: /auth/me is authenticated by the request
        // interceptor, which reads the token from storage.
        saveAccessToken(accessToken)

        // The login response carries the account too, but /auth/me is what
        // proves the stored token actually authenticates — the same check a
        // reload performs. Discovering a bad token here beats discovering it on
        // the user's first real action.
        const account = await getCurrentUser({ signal: controller.signal })
        setUser(account)
        return true
      } catch (caught) {
        // Everything the API layer throws is an ApiError with a message that is
        // safe to render; anything else is a cancellation and needs no report.
        clearAccessToken()
        setUser(null)
        if (caught instanceof ApiError) setError(caught.message)
        return false
      } finally {
        endRequest(controller)
      }
    },
    [beginRequest, endRequest],
  )

  /**
   * Create an account and sign the new user straight in.
   *
   * The backend returns the account, not a token, so the session is not a gift
   * of registering — it is earned by exchanging the very credentials that were
   * just accepted for one, on the same request. That second call is what makes
   * this a real session rather than an invented one: the token comes from
   * /auth/login and is confirmed by /auth/me, exactly as a returning user's is.
   *
   * The sign-in is deliberately *not* delegated to `login` above: that helper
   * opens with `beginRequest()`, which aborts whatever is in flight — here,
   * this very call. So the exchange runs inline on the controller already held.
   *
   * If the account is created but the sign-in leg fails, the account still
   * exists; the caller is told so it can send the user to the sign-in form
   * rather than lose the registration behind an error.
   */
  const register = useCallback(
    async ({ email, password }) => {
      const controller = beginRequest()

      try {
        try {
          await registerRequest({ email, password, signal: controller.signal })
        } catch (caught) {
          if (caught instanceof ApiError) setError(caught.message)
          return false
        }

        // Past this point the account exists. A failure now is a failure to
        // open a session, not a failure to register, so it reports
        // 'registered': the caller must not tell the user to try creating the
        // same account again, because that attempt would 409.
        try {
          const { accessToken } = await loginRequest({
            email,
            password,
            signal: controller.signal,
          })
          if (!accessToken) return 'registered'

          saveAccessToken(accessToken)

          const account = await getCurrentUser({ signal: controller.signal })
          setUser(account)
          return true
        } catch {
          // Leave no half-session behind: a token that did not survive
          // /auth/me is worth less than none at all.
          clearAccessToken()
          setUser(null)
          return 'registered'
        }
      } finally {
        endRequest(controller)
      }
    },
    [beginRequest, endRequest],
  )

  const logout = useCallback(() => {
    clearSession()
    setError(null)
  }, [clearSession])

  const clearError = useCallback(() => setError(null), [])

  const value = useMemo(
    () => ({
      user,
      isAuthenticated: user !== null,
      // One flag for the UI: restoring a session and submitting a form are
      // different reasons to wait, but both mean "a request is in flight".
      isLoading: isRestoring || isSubmitting,
      isRestoring,
      error,
      login,
      register,
      logout,
      clearError,
    }),
    [user, isRestoring, isSubmitting, error, login, register, logout, clearError],
  )

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}
