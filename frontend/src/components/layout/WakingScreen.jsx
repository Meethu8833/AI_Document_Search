/**
 * The full-screen wait shown while the first request to the API is in flight.
 *
 * The API is hosted on a free tier that stops the container after a period of
 * inactivity, so the first request of a session can take the better part of a
 * minute while it starts back up. Every later request is fast. The screen shows
 * nothing but the animation; the wait is announced to screen readers only.
 *
 * The animation is a book riffling its pages — a document-search app waiting on
 * its own documents. It is pure CSS: a 3D scene holding a few absolutely
 * stacked leaves, each running the same `page-flip` cycle on a stagger.
 */

/** Leaves in flight. Enough to read as a book, few enough to stay legible. */
const PAGE_COUNT = 4

/** One full flip cycle, in ms. Must match the `page-flip` animation duration. */
const FLIP_CYCLE_MS = 1800

export default function WakingScreen({ label = 'Loading', fullscreen = true }) {
  return (
    <div
      className={`flex items-center justify-center bg-slate-50 px-6 ${
        fullscreen ? 'min-h-dvh' : 'min-h-0 flex-1'
      }`}
    >
      <div className="flex w-full max-w-sm flex-col items-center text-center">
        {/* The book. `perspective` is what turns the leaves' rotateY into a
            swing through space rather than a flat horizontal squash. */}
        <div
          className="relative h-16 w-24"
          style={{ perspective: '600px' }}
          aria-hidden="true"
        >
          {/* Left and right halves of the open book, lying still under the
              leaves so the flip has a surface to travel over. */}
          <div className="absolute inset-y-0 left-0 w-1/2 rounded-l-sm border border-r-0 border-slate-300 bg-white shadow-sm" />
          <div className="absolute inset-y-0 right-0 w-1/2 rounded-r-sm border border-l-0 border-slate-300 bg-white shadow-sm" />

          {/* The spine: a hairline seam, and the axis every leaf turns on. */}
          <div className="absolute inset-y-0 left-1/2 w-px -translate-x-1/2 bg-slate-300" />

          {/* The leaves. Each is the right-hand half, hinged at the spine, and
              starts its cycle earlier than the one before it — a negative delay
              starts an animation already in progress, so the riffle is running
              at full speed on the very first frame instead of easing in. */}
          {Array.from({ length: PAGE_COUNT }, (_, i) => (
            <div
              key={i}
              className="animate-page-flip absolute inset-y-0 left-1/2 w-1/2 rounded-r-sm border border-l-0 border-slate-300 bg-white"
              style={{ animationDelay: `-${(i * FLIP_CYCLE_MS) / PAGE_COUNT}ms` }}
            />
          ))}
        </div>

        <span className="sr-only" role="status" aria-live="polite">
          {`${label}…`}
        </span>
      </div>
    </div>
  )
}
