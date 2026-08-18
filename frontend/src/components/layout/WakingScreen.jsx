import { useEffect, useState } from 'react'
import GooeyLoader from './GooeyLoader'

/**
 * The full-screen wait shown while the first request to the API is in flight.
 *
 * The API is hosted on a free tier that stops the container after a period of
 * inactivity, so the first request of a session can take the better part of a
 * minute while it starts back up. Every later request is fast. A bare spinner
 * is right for the common case — a warm server answers in a few hundred
 * milliseconds — but held for fifty seconds it reads as a hang, and people
 * reload, which starts the wait over.
 *
 * So the screen escalates with the wait rather than saying everything at once:
 * silent at first, then an explanation, then a reassurance that it is nearly
 * done. Nothing here can shorten the wait; the goal is only that a long one
 * looks deliberate instead of broken.
 */

/** Wait, in ms, before admitting anything is unusual. */
const EXPLAIN_AFTER_MS = 2500

/** Wait, in ms, after which the wake-up is treated as nearly over. */
const REASSURE_AFTER_MS = 15000

/** Wait, in ms, after which something is more likely wrong than slow. */
const APOLOGISE_AFTER_MS = 55000

const STAGES = [
  {
    after: 0,
    title: null,
    detail: null,
  },
  {
    after: EXPLAIN_AFTER_MS,
    title: 'Waking up the server',
    detail:
      'The free hosting tier puts the API to sleep when nobody has used it for a while. Starting it back up takes up to a minute — but only this once.',
  },
  {
    after: REASSURE_AFTER_MS,
    title: 'Almost there',
    detail:
      'The server is starting. Once it is up, everything else in the app responds immediately.',
  },
  {
    after: APOLOGISE_AFTER_MS,
    title: 'Still waiting',
    detail:
      'This is taking longer than a normal cold start. The server may be under load — reloading the page is safe if it does not clear shortly.',
  },
]

/**
 * @param {object} props
 * @param {string} [props.label] Screen-reader description of what is loading.
 */
export default function WakingScreen({ label = 'Loading' }) {
  const [elapsed, setElapsed] = useState(0)

  // One interval for the whole screen, ticking once a second: the copy only
  // changes at second boundaries, so anything finer would re-render for nothing.
  useEffect(() => {
    const startedAt = Date.now()
    const id = setInterval(() => setElapsed(Date.now() - startedAt), 1000)
    return () => clearInterval(id)
  }, [])

  // The last stage whose threshold has passed.
  const stage = STAGES.reduce(
    (current, candidate) => (elapsed >= candidate.after ? candidate : current),
    STAGES[0],
  )

  return (
    <div className="flex min-h-dvh items-center justify-center bg-[#0f2031] px-6">
      <div className="flex w-full max-w-md flex-col items-center text-center">
        <GooeyLoader className="h-32 w-80" />

        {/* Reserves the space the copy will occupy, so its arrival does not
            shift the loader up the screen. */}
        <div className="mt-6 min-h-[6.5rem] max-w-sm">
          {stage.title && (
            <>
              <p className="text-base font-semibold text-slate-100">{stage.title}</p>
              <p className="mt-2 text-sm leading-relaxed text-slate-400">{stage.detail}</p>
            </>
          )}
        </div>

        <span className="sr-only" role="status" aria-live="polite">
          {stage.title ? `${stage.title}. ${stage.detail}` : `${label}…`}
        </span>
      </div>
    </div>
  )
}
