import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ApiError } from '../api/client'
import { startGuestSession } from '../api/guestApi'
import { clearGuestId, loadGuestId, saveGuestId } from '../utils/guestStorage'
import { GuestContext } from './guestContext'

/**
 * Owns the anonymous visitor's session id and their remaining allowance.
 *
 * The counts here are a *mirror*, never a source of truth. The server decides
 * how many free questions remain and reports the number on each response; this
 * provider stores what it was told so the UI can render it without an extra
 * round trip. Nothing in the browser can grant itself another question by
 * editing state — the next request is still checked server-side.
 *
 * A session is started lazily: only when there is no signed-in user, and only
 * once, so signing in never provokes a pointless guest session.
 *
 * @param {object}          props
 * @param {boolean}         props.enabled  False while a user is signed in.
 * @param {React.ReactNode} props.children
 */
export default function GuestProvider({ enabled, children }) {
  const [guestId, setGuestId] = useState(loadGuestId)
  const [isStarting, setIsStarting] = useState(false)
  const [error, setError] = useState(null)
  const [limits, setLimits] = useState(null)

  const abortRef = useRef(null)
  // Guards against StrictMode's double-invoke and against a re-render starting
  // a second session while the first request is still in flight.
  const isStartingRef = useRef(false)

  const begin = useCallback(async () => {
    if (isStartingRef.current) return
    isStartingRef.current = true

    abortRef.current?.abort()
    const controller = new AbortController()
    abortRef.current = controller

    // Yield before touching state. Called from an effect, a synchronous
    // setState here would start a cascading render; after an await it is an
    // ordinary async update, which is what this always was in spirit — the
    // request is the point, the spinner is a consequence of it.
    await Promise.resolve()
    if (controller.signal.aborted) {
      isStartingRef.current = false
      return
    }

    setIsStarting(true)
    setError(null)

    try {
      const { guestId: id, limits: allowance } = await startGuestSession({
        signal: controller.signal,
      })
      saveGuestId(id)
      setGuestId(id)
      setLimits(allowance)
    } catch (caught) {
      // Anything that is not an ApiError is a cancellation and needs no report.
      if (caught instanceof ApiError) setError(caught.message)
    } finally {
      isStartingRef.current = false
      if (abortRef.current === controller) {
        abortRef.current = null
        setIsStarting(false)
      }
    }
  }, [])

  // Start a session once, and only for a visitor who is not signed in. A stored
  // id is reused as-is: its remaining allowance is unknown until the first
  // response reports it, which is exactly right — the server is the authority,
  // and guessing here would show a count that might be wrong.
  useEffect(() => {
    if (!enabled) return
    if (guestId !== null) return

    // `begin` awaits before it writes any state, so this does not cascade a
    // render; the lint rule matches the call statically and cannot see that.
    // Starting the session *is* effect-shaped work — a request to an external
    // system on mount — so the effect is the right home for it.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void begin()
  }, [enabled, guestId, begin])

  // Drop an in-flight request if the provider unmounts (e.g. on sign-in).
  useEffect(() => () => abortRef.current?.abort(), [])

  /**
   * Apply counts the server just reported.
   *
   * Called with whatever a response carried, so a partial update — the chat
   * route reports questions, the upload route reports uploads — leaves the
   * other figures untouched.
   */
  const syncLimits = useCallback((partial) => {
    if (!partial) return
    setLimits((previous) => ({ ...previous, ...partial }))
  }, [])

  /** The server refused for want of allowance: reflect that immediately. */
  const exhaustQuestions = useCallback(() => {
    setLimits((previous) => ({
      ...previous,
      questionsRemaining: 0,
      questionsUsed: previous?.questionsLimit ?? previous?.questionsUsed ?? 0,
    }))
  }, [])

  /**
   * Abandon this session and start a new one.
   *
   * Used when the server says the id is unknown or expired — after a restart,
   * say. It is not a way around the limits: the new session's allowance comes
   * from the server, and an id that was merely *spent* is refused with a
   * different code that does not lead here.
   */
  const restart = useCallback(async () => {
    clearGuestId()
    setGuestId(null)
    setLimits(null)
    await begin()
  }, [begin])

  const value = useMemo(() => {
    const questionsLimit = limits?.questionsLimit ?? 0
    const questionsRemaining = limits?.questionsRemaining ?? questionsLimit
    const uploadsLimit = limits?.uploadsLimit ?? 0
    const uploadsRemaining = limits?.uploadsRemaining ?? uploadsLimit

    return {
      guestId,
      isStarting,
      error,
      questionsLimit,
      questionsRemaining,
      uploadsLimit,
      uploadsRemaining,
      allowedExtensions: limits?.allowedExtensions ?? [],
      // Before the first response there is no count to go on, so the UI stays
      // permissive and lets the server be the one to say no. Blocking the
      // composer on an unknown would strand a visitor who has questions left.
      hasQuestionsLeft: limits === null || questionsRemaining > 0,
      hasUploadsLeft: limits === null || uploadsRemaining > 0,
      syncLimits,
      exhaustQuestions,
      restart,
    }
  }, [guestId, isStarting, error, limits, syncLimits, exhaustQuestions, restart])

  return <GuestContext.Provider value={value}>{children}</GuestContext.Provider>
}
