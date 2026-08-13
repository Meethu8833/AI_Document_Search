import { SpinnerIcon } from '../icons/Icons'

/**
 * The primary action of an authentication form.
 *
 * Disabled while a request is in flight, which is what stops a double
 * submission creating two accounts or two sign-in attempts. The label changes
 * with the state so the wait is described, not just spun at.
 *
 * @param {object}  props
 * @param {boolean} props.isLoading
 * @param {string}  props.label
 * @param {string}  props.loadingLabel
 */
export default function AuthSubmitButton({ isLoading, label, loadingLabel }) {
  return (
    <button
      type="submit"
      disabled={isLoading}
      className="flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-600 px-3 py-2.5 text-sm font-medium text-white transition-colors hover:bg-indigo-700 focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-60"
    >
      {isLoading && <SpinnerIcon className="h-4 w-4" />}
      {isLoading ? loadingLabel : label}
    </button>
  )
}
