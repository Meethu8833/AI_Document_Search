/**
 * The full-screen wait shown while the first request to the API is in flight.
 *
 * The API is hosted on a free tier that stops the container after a period of
 * inactivity, so the first request of a session can take the better part of a
 * minute while it starts back up. Every later request is fast. The screen shows
 * nothing but the animation; the wait is announced to screen readers only.
 *
 * The animation is an open book turning its pages — a document-search app
 * waiting on its own documents. It is one inline SVG: a blue cover, two curved
 * page blocks, and a few leaves over the right-hand block that turn on a
 * stagger. Drawn in the flat-illustration style of the reference art — heavy
 * navy outlines, white pages, blue cover — because at 96px a book only reads as
 * a book if its silhouette is outlined and its pages are curved.
 */

/** Leaves in flight. Enough to read as a riffle, few enough to stay legible. */
const PAGE_COUNT = 3

/** One full turn cycle, in ms. Must match the `page-flip` animation duration. */
const FLIP_CYCLE_MS = 1800

/** Navy of the outlines, matching the reference art. */
const INK = '#25316b'

/** The cover blue. */
const COVER = '#2b8fd6'

/** Shadowed underside of the cover, where it curves away from the light. */
const COVER_SHADE = '#1c6fae'

/** Page shadow near the spine, giving the block some thickness. */
const PAGE_SHADE = '#c7cbe0'

export default function WakingScreen({ label = 'Loading', fullscreen = true }) {
  return (
    <div
      className={`flex items-center justify-center bg-slate-50 px-6 ${
        fullscreen ? 'min-h-dvh' : 'min-h-0 flex-1'
      }`}
    >
      <div className="flex w-full max-w-sm flex-col items-center text-center">
        <svg
          viewBox="0 0 120 96"
          className="h-24 w-30"
          fill="none"
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden="true"
          focusable="false"
        >
          {/* The cover, drawn as one piece dipping at the spine so the book
              sits in the same soft V as the reference. */}
          <path
            d="M4 22c15-9 37-8 56 8 19-16 41-17 56-8v52c-15-9-37-8-56 8-19-16-41-17-56-8V22Z"
            fill={COVER}
            stroke={INK}
            strokeWidth="4"
          />
          {/* The cover's shaded lower lip, hinting at its thickness. */}
          <path
            d="M4 64c15-9 37-8 56 8 19-16 41-17 56-8v10c-15-9-37-8-56 8-19-16-41-17-56-8V64Z"
            fill={COVER_SHADE}
            stroke={INK}
            strokeWidth="4"
          />

          {/* Left-hand page block, curving up from the spine. */}
          <path
            d="M13 30c12-6 29-4 45 8v42c-16-12-33-13-45-8V30Z"
            fill="#fff"
            stroke={INK}
            strokeWidth="4"
          />
          {/* Its shadow along the spine, so the two blocks read as separate. */}
          <path d="M55 44v32" stroke={PAGE_SHADE} strokeWidth="6" opacity="0.55" />
          {/* Text lines. Curved to follow the page, not straight rules. */}
          <path
            d="M22 41c9-3 18-1 26 4M22 51c9-3 18-1 26 4M22 61c9-3 18-1 26 4"
            stroke={PAGE_SHADE}
            strokeWidth="3"
          />

          {/* Right-hand page block: the settled pages the leaves land on. */}
          <path
            d="M107 30c-12-6-29-4-45 8v42c16-12 33-13 45-8V30Z"
            fill="#fff"
            stroke={INK}
            strokeWidth="4"
          />
          <path
            d="M98 41c-9-3-18-1-26 4M98 51c-9-3-18-1-26 4M98 61c-9-3-18-1-26 4"
            stroke={PAGE_SHADE}
            strokeWidth="3"
          />

          {/* The turning leaves. Each is the right-hand page hinged at the
              spine (x=61), squashing to nothing and opening out again. A
              negative delay starts each one already mid-cycle, so the riffle
              runs at full speed on the very first frame instead of easing in. */}
          {Array.from({ length: PAGE_COUNT }, (_, i) => (
            <path
              key={i}
              className="animate-page-flip"
              d="M107 30c-12-6-29-4-45 8v42c16-12 33-13 45-8V30Z"
              fill="#fff"
              stroke={INK}
              strokeWidth="4"
              // Without this the squash scales the stroke too, and a leaf
              // mid-turn wears a visibly heavier outline than the page under it.
              vectorEffect="non-scaling-stroke"
              style={{
                transformOrigin: '61px 60px',
                animationDelay: `-${(i * FLIP_CYCLE_MS) / PAGE_COUNT}ms`,
              }}
            />
          ))}

        </svg>

        <span className="sr-only" role="status" aria-live="polite">
          {`${label}…`}
        </span>
      </div>
    </div>
  )
}
