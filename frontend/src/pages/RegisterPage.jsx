import { useState } from 'react'
import { useAuth } from '../context/authContext'
import AuthField from '../components/auth/AuthField'
import AuthLayout from '../components/auth/AuthLayout'
import AuthSubmitButton from '../components/auth/AuthSubmitButton'
import {
  validateConfirmation,
  validateEmail,
  validatePassword,
} from '../utils/validation'

/**
 * The account creation screen.
 *
 * Registering signs the user in and drops them straight into the chat: the
 * provider exchanges the credentials it just used for a token, so a new account
 * never has to retype the password it was created with. Nothing here navigates
 * on success — the session flips `isAuthenticated` and the gate above renders
 * the app in this screen's place.
 *
 * `onRegistered` is the fallback for the one case that is not a session: the
 * account was created but the sign-in leg did not complete. The account exists,
 * so the user is handed to the sign-in form rather than asked to register again
 * (which would fail as a duplicate).
 *
 * The confirmation field never leaves the browser: it is a check on the typing,
 * not a field the API knows about. Neither password is persisted or logged.
 *
 * @param {object}   props
 * @param {Function} props.onRegistered      Called with the email when the
 *   account was created but no session was opened.
 * @param {Function} props.onNavigateToLogin
 */
export default function RegisterPage({
  onRegistered,
  onNavigateToLogin,
  onCancel = null,
}) {
  const { register, isLoading, error, clearError } = useAuth()

  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [confirmation, setConfirmation] = useState('')
  const [fieldErrors, setFieldErrors] = useState({})

  async function handleSubmit(event) {
    event.preventDefault()
    if (isLoading) return

    const errors = {
      email: validateEmail(email),
      password: validatePassword(password),
      confirmation: validateConfirmation(password, confirmation),
    }
    if (errors.email || errors.password || errors.confirmation) {
      setFieldErrors(errors)
      clearError()
      return
    }

    setFieldErrors({})

    const trimmedEmail = email.trim()
    // Only the email and the password are sent: `confirmation` is a local
    // check and the backend has no field for it.
    const outcome = await register({ email: trimmedEmail, password })

    // Clear the credentials either way. On success this component is about to
    // be replaced by the app; on failure the user retypes them.
    setPassword('')
    setConfirmation('')

    // `true` means a live session: the gate swaps this screen for the chat, so
    // there is nothing to navigate to. Only the in-between case — account made,
    // session not — needs the sign-in form.
    if (outcome === 'registered') onRegistered(trimmedEmail)
  }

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
      title="Create an account"
      subtitle="Start searching and chatting with your documents."
      error={error}
      onSubmit={handleSubmit}
      onCancel={onCancel}
      footer={
        <>
          Already have an account?{' '}
          <button
            type="button"
            onClick={onNavigateToLogin}
            className="rounded font-medium text-indigo-600 transition-colors hover:text-indigo-700 focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2"
          >
            Sign in
          </button>
        </>
      }
    >
      <AuthField
        id="register-email"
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
        id="register-password"
        label="Password"
        type="password"
        value={password}
        onChange={handleChange(setPassword, 'password')}
        autoComplete="new-password"
        placeholder="Choose a password"
        message={fieldErrors.password}
        disabled={isLoading}
      />

      <AuthField
        id="register-confirmation"
        label="Confirm password"
        type="password"
        value={confirmation}
        onChange={handleChange(setConfirmation, 'confirmation')}
        autoComplete="new-password"
        placeholder="Re-enter your password"
        message={fieldErrors.confirmation}
        disabled={isLoading}
      />

      <AuthSubmitButton
        isLoading={isLoading}
        label="Create account"
        loadingLabel="Creating account…"
      />
    </AuthLayout>
  )
}
