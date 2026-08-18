/**
 * The indeterminate loading indicator: two blobs that drift together, fuse into
 * a single shape, and pull apart again.
 *
 * The fusing is what makes it read as one organism rather than two circles, and
 * it cannot be done with CSS alone — border-radius and transforms never merge
 * two elements' outlines. The trick is the classic "gooey" filter: blur the
 * shapes so their edges bleed into each other, then push alpha through a steep
 * contrast curve so the blurred midtones snap back to either fully opaque or
 * fully transparent. Where two blurs overlap, the combined alpha clears the
 * threshold and the shapes weld; where one blur falls off alone, it is cut back
 * to a crisp edge.
 *
 * The filter is defined once inside this component's own <svg>, so the effect
 * travels with the component and needs nothing in the global stylesheet.
 */

/** How long one merge-and-separate cycle takes. */
const CYCLE_SECONDS = 2.4

/**
 * @param {object} props
 * @param {string} [props.className] Sizing for the wrapper. Keep it near the
 *   viewBox's 2.5:1 ratio, or the art is letterboxed. Do not shrink it much
 *   below the default: the merge is a blur-and-threshold effect, and under
 *   roughly 200px wide the falloff spans too few pixels to resolve, which
 *   flattens the outer edges into straight lines.
 */
export default function GooeyLoader({ className = 'h-32 w-80' }) {
  return (
    <div className={`shrink-0 ${className}`} aria-hidden="true">
      <svg
        viewBox="0 0 200 80"
        className="h-full w-full overflow-visible"
        role="presentation"
        focusable="false"
      >
        <defs>
          {/* Left-to-right teal → cyan, matching the reference's cool ramp. */}
          <linearGradient id="gooey-fill" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stopColor="#2bf5c8" />
            <stop offset="55%" stopColor="#12d7e8" />
            <stop offset="100%" stopColor="#0bb6f5" />
          </linearGradient>

          {/* The filter region has to be roomier than the default -10%/+20%,
              or the blur is clipped at the shapes' bounding box and the outer
              blobs are sliced flat where the region ends. */}
          <filter id="gooey-merge" x="-60%" y="-60%" width="220%" height="220%">
            <feGaussianBlur in="SourceGraphic" stdDeviation="4" result="blurred" />
            {/* The alpha ramp is the whole effect: multiplying alpha by 12 and
                subtracting 6 maps the blur's soft falloff back to a hard edge.
                The blur radius and this ramp are a matched pair — a wider blur
                against a steeper ramp flattens the falloff so far that circles
                come out as rounded rectangles.
                Overlapping blurs sum past the threshold and weld into one
                outline; an isolated blur falls below it and is cut back to a
                crisp circle. The result is the filter's only output — blending
                the unfiltered source back on top would redraw the separate
                circles and undo the merge. */}
            <feColorMatrix
              in="blurred"
              type="matrix"
              values="1 0 0 0 0
                      0 1 0 0 0
                      0 0 1 0 0
                      0 0 0 12 -6"
            />
          </filter>
        </defs>

        <g filter="url(#gooey-merge)" fill="url(#gooey-fill)">
          {/* The lone blob: holds its position and only breathes slightly, so
              the eye has something stable to measure the others against. */}
          <circle cx="42" cy="40" r="17">
            <animate
              attributeName="r"
              values="17; 15; 17"
              dur={`${CYCLE_SECONDS}s`}
              repeatCount="indefinite"
              calcMode="spline"
              keyTimes="0; 0.5; 1"
              keySplines="0.45 0 0.55 1; 0.45 0 0.55 1"
            />
          </circle>

          {/* The pair that does the work: they swing toward each other until
              their blurs overlap and the filter welds them into one peanut,
              then separate. */}
          <circle cy="40" r="20">
            <animate
              attributeName="cx"
              values="104; 118; 104"
              dur={`${CYCLE_SECONDS}s`}
              repeatCount="indefinite"
              calcMode="spline"
              keyTimes="0; 0.5; 1"
              keySplines="0.45 0 0.55 1; 0.45 0 0.55 1"
            />
          </circle>
          <circle cy="40" r="20">
            <animate
              attributeName="cx"
              values="138; 124; 138"
              dur={`${CYCLE_SECONDS}s`}
              repeatCount="indefinite"
              calcMode="spline"
              keyTimes="0; 0.5; 1"
              keySplines="0.45 0 0.55 1; 0.45 0 0.55 1"
            />
          </circle>
        </g>
      </svg>
    </div>
  )
}
