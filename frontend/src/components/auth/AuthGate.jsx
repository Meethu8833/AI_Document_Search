import { useCallback, useState } from 'react'
import { useAuth } from '../../context/authContext'
import GuestProvider from '../../context/GuestProvider'
import LoginPage from '../../pages/LoginPage'
import RegisterPage from '../../pages/RegisterPage'
import WakingScreen from '../layout/WakingScreen'

/**
 * Decides what the current session lets you see.
 *
 * There are four states, and the order they are checked in matters:
 *
 * 1. **Restoring.** A stored token is being confirmed, so neither answer is
 *    known yet and a placeholder is rendered. Checking `isAuthenticated` first
 *    would flash a screen at every returning user for one `/auth/me` round trip.
 * 2. **Signed in.** The application, unmetered.
 * 3. **Sign-in or registration requested.** Shown only because the visitor
 *    asked for it — never as the default.
 * 4. **Otherwise: guest.** The application again, wrapped in `GuestProvider`
 *    and metered by the server.
 *
 * The default landing state used to be the sign-in form. It is now the app
 * itself: a visitor can upload a text file and ask a couple of questions before
 * being asked for anything. The auth screens became somewhere you *go*, which
 * is why they now take an "onCancel" — a dead end is fine when it is the only
 * screen, but not when there is a working app behind it.
 *
 * @param {object}          props
 * @param {React.ReactNode} props.children The application.
 */
export default function AuthGate({ children }) {
  const { isAuthenticated, isRestoring } = useAuth()
  /** `null` = show the app; otherwise the auth screen being visited. */
  const [view, setView] = useState(null)
  const [notice, setNotice] = useState(null)

  const showApp = useCallback(() => {
    setNotice(null)
    setView(null)
  }, [])

  if (isRestoring) {
    // Usually a few hundred milliseconds, so this stays wordless at first —
    // but the API sleeps when idle on its free tier, and the request that
    // wakes it can take most of a minute. WakingScreen keeps quiet for the
    // common case and explains itself only once the wait is long enough to
    // look like a hang.
    return <WakingScreen label="Restoring your session" />
  }

  // A signed-in user gets the app with no guest provider at all, so nothing
  // counts their questions and no guest session is ever started for them. The
  // navigation callbacks are omitted: there is no free tier to leave.
  if (isAuthenticated) {
    return typeof children === 'function' ? children({}) : children
  }

  if (view === 'register') {
    return (
      <RegisterPage
        onRegistered={(email) => {
          // Say which account was created: the user typed it, and seeing it
          // confirms the sign-in form is about to ask for the same one.
          setNotice(`Account created for ${email}. Sign in to continue.`)
          setView('login')
        }}
        onNavigateToLogin={() => {
          setNotice(null)
          setView('login')
        }}
        onCancel={showApp}
      />
    )
  }

  if (view === 'login') {
    return (
      <LoginPage
        notice={notice}
        onNavigateToRegister={() => {
          setNotice(null)
          setView('register')
        }}
        onCancel={showApp}
      />
    )
  }

  // The default: the app, as a guest.
  //
  // `enabled` is what stops a guest session being started for someone who is
  // merely passing through the sign-in form — it is only true when the guest
  // app is actually on screen.
  return (
    <GuestProvider enabled={!isAuthenticated}>
      {typeof children === 'function'
        ? children({ onSignIn: () => setView('login'), onSignUp: () => setView('register') })
        : children}
    </GuestProvider>
  )
}
