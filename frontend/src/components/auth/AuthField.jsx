/**
 * One labelled input in an authentication form.
 *
 * The label is a real `<label htmlFor>` rather than a placeholder, so the field
 * stays announced once it has a value. A field-level message is tied to the
 * input with `aria-describedby` and mirrored by `aria-invalid`, so the reason a
 * submission was refused reaches a screen reader and not only the eye.
 *
 * @param {object}   props
 * @param {string}   props.id
 * @param {string}   props.label
 * @param {string}   props.type
 * @param {string}   props.value
 * @param {Function} props.onChange       Called with the raw string value.
 * @param {string}   props.autoComplete
 * @param {string}  [props.placeholder]
 * @param {string}  [props.message]       Validation copy for this field.
 * @param {boolean} [props.disabled]
 * @param {boolean} [props.autoFocus]
 */
export default function AuthField({
  id,
  label,
  type,
  value,
  onChange,
  autoComplete,
  placeholder,
  message = null,
  disabled = false,
  autoFocus = false,
}) {
  const messageId = `${id}-message`

  return (
    <div>
      <label htmlFor={id} className="mb-1.5 block text-sm font-medium text-slate-700">
        {label}
      </label>
      <input
        id={id}
        name={id}
        type={type}
        value={value}
        onChange={(event) => onChange(event.target.value)}
        autoComplete={autoComplete}
        placeholder={placeholder}
        disabled={disabled}
        // The form is the whole page and the only thing to do on it, so
        // focusing the first field saves a keystroke without stealing focus
        // from anything else on screen.
        autoFocus={autoFocus}
        aria-invalid={message ? 'true' : undefined}
        aria-describedby={message ? messageId : undefined}
        className={`w-full rounded-lg border px-3 py-2 text-sm text-slate-900 transition-colors placeholder:text-slate-400 focus:ring-1 focus:outline-none disabled:cursor-not-allowed disabled:bg-slate-50 disabled:text-slate-500 ${
          message
            ? 'border-rose-300 focus:border-rose-500 focus:ring-rose-500'
            : 'border-slate-200 focus:border-indigo-500 focus:ring-indigo-500'
        }`}
      />
      {message && (
        <p id={messageId} className="mt-1.5 text-xs text-rose-700">
          {message}
        </p>
      )}
    </div>
  )
}
