import { SparkIcon } from '../icons/Icons'

/**
 * The centred card the sign-in and registration forms are drawn in.
 *
 * Both pages are the same page with different fields, so the chrome — the
 * branded header, the card, the error region, the footer link — lives here and
 * the pages stay as just their form. Keeping the error region here also keeps
 * its `role="alert"` in one place, so the two pages cannot drift on how a
 * failure is announced.
 *
 * @param {object}          props
 * @param {string}          props.title
 * @param {string}          props.subtitle
 * @param {string|null}     [props.error]    Safe, user-facing copy only.
 * @param {string|null}     [props.notice]   Confirmation, e.g. after registering.
 * @param {Function}        props.onSubmit
 * @param {React.ReactNode} props.children   The fields and the submit button.
 * @param {React.ReactNode} props.footer     The link to the other page.
 * @param {Function}       [props.onCancel]  Returns to the app. Omitted when
 *   there is no app to return to, in which case no escape link is rendered.
 */
export default function AuthLayout({
  title,
  subtitle,
  error = null,
  notice = null,
  onSubmit,
  children,
  footer,
  onCancel = null,
}) {
  return (
    <div className="flex min-h-dvh flex-col items-center justify-center bg-slate-50 px-4 py-10">
      <div className="w-full max-w-[400px]">
        <div className="mb-6 flex flex-col items-center text-center">
          <span className="mb-3 flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-sm shadow-indigo-600/20">
            <SparkIcon className="h-[22px] w-[22px]" />
          </span>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900">
            {title}
          </h1>
          <p className="mt-1 text-sm text-slate-500">{subtitle}</p>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          {/* `noValidate` hands validation to the page's own checks: the browser
              bubble cannot be styled, disappears on blur and is not announced
              reliably, so the inline messages below the fields do that job. */}
          <form onSubmit={onSubmit} noValidate className="space-y-4">
            {notice && (
              <p
                role="status"
                className="rounded-lg bg-emerald-50 px-3 py-2 text-sm leading-relaxed text-emerald-900"
              >
                {notice}
              </p>
            )}

            {/* Always rendered so screen readers pick up the message when it
                appears, rather than the region itself arriving with it. */}
            <div aria-live="polite">
              {error && (
                <p
                  role="alert"
                  className="rounded-lg bg-rose-50 px-3 py-2 text-sm leading-relaxed break-anywhere text-rose-900"
                >
                  {error}
                </p>
              )}
            </div>

            {children}
          </form>
        </div>

        <p className="mt-5 text-center text-sm text-slate-600">{footer}</p>

        {/* Only rendered when there is somewhere to go back to. These screens
            used to be the entire signed-out experience — a dead end by
            necessity — but a guest arriving here from a working app must be
            able to change their mind without losing it. */}
        {onCancel && (
          <p className="mt-3 text-center text-sm">
            <button
              type="button"
              onClick={onCancel}
              className="rounded font-medium text-slate-500 transition-colors hover:text-slate-700 focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2"
            >
              Continue without an account
            </button>
          </p>
        )}
      </div>
    </div>
  )
}
