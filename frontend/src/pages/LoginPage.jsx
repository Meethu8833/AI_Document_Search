import { useState } from 'react'
import { useAuth } from '../context/authContext'
import AuthField from '../components/auth/AuthField'
import AuthLayout from '../components/auth/AuthLayout'
import AuthSubmitButton from '../components/auth/AuthSubmitButton'
import { validateEmail, validatePassword } from '../utils/validation'

/**
 * The sign-in screen shown whenever no session is active.
 *
 * The password lives in this component's state for exactly as long as the form
 * is open: it is sent to the sign-in endpoint, cleared on failure, and gone
 * with the component on success. It is never persisted, never logged, and never
 * put anywhere the token goes.
 *
 * @param {object}   props
 * @param {Function} props.onNavigateToRegister
 * @param {string}  [props.notice]   Confirmation carried over from registering.
 * @param {Function} [props.onCancel] Returns to the guest app.
 */
export default function LoginPage({
  onNavigateToRegister,
  notice = null,
  onCancel = null,
}) {
  const { login, isLoading, error, clearError } = useAuth()

  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [fieldErrors, setFieldErrors] = useState({})

  async function handleSubmit(event) {
    event.preventDefault()
    if (isLoading) return

    const errors = {
      email: validateEmail(email),
      password: validatePassword(password),
    }
    // A local problem is the user's to fix first; sending the request anyway
    // would answer a question they already know the answer to.
    if (errors.email || errors.password) {
      setFieldErrors(errors)
      clearError()
      return
    }

    setFieldErrors({})

    // The email is trimmed to match how the backend normalizes it, so a stray
    // copy-paste space is not the difference between signing in and not. The
    // password is sent exactly as typed.
    const succeeded = await login({ email: email.trim(), password })

    // Whether it worked or not, the password has done its job. On failure the
    // user retypes it — a cheap price for not leaving a credential sitting in
    // state behind a visible error message.
    if (!succeeded) setPassword('')
  }

  /** Typing is an attempt to fix the problem; stop showing the old one. */
  function handleChange(setter, field) {
    return (value) => {
      setter(value)
      if (fieldErrors[field]) {
        setFieldErrors((previous) => ({ ...previous, [field]: null }))
      }
      if (error) clearError()
    }
  }

  return (
    <AuthLayout
      title="Sign in"
      subtitle="Search and chat with your documents."
      error={error}
      notice={notice}
      onSubmit={handleSubmit}
      onCancel={onCancel}
      footer={
        <>
          Don&apos;t have an account?{' '}
          <button
            type="button"
            onClick={onNavigateToRegister}
            className="rounded font-medium text-indigo-600 transition-colors hover:text-indigo-700 focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2"
          >
            Create one
          </button>
        </>
      }
    >
      <AuthField
        id="login-email"
        label="Email"
        type="email"
        value={email}
        onChange={handleChange(setEmail, 'email')}
        autoComplete="email"
        placeholder="you@example.com"
        message={fieldErrors.email}
        disabled={isLoading}
        autoFocus
      />

      <AuthField
        id="login-password"
        label="Password"
        type="password"
        value={password}
        onChange={handleChange(setPassword, 'password')}
        autoComplete="current-password"
        placeholder="Your password"
        message={fieldErrors.password}
        disabled={isLoading}
      />

      <AuthSubmitButton
        isLoading={isLoading}
        label="Sign in"
        loadingLabel="Signing in…"
      />
    </AuthLayout>
  )
}
