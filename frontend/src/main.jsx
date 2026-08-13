import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.jsx'
import AuthGate from './components/auth/AuthGate.jsx'
import AuthProvider from './context/AuthProvider.jsx'

createRoot(document.getElementById('root')).render(
  <StrictMode>
    {/* The provider owns the session; the gate decides what the session lets
        you see. `App` now mounts for a guest as well as for a signed-in user,
        so it renders the same chat experience either way and lets the guest
        state decide what is limited. Signing out still discards its state,
        including the loaded document catalog. */}
    <AuthProvider>
      <AuthGate>
        {/* A function, not an element: signed out, the gate renders `App` inside
            its GuestProvider and hands down the two ways to leave the free tier.
            Signed in, the gate calls this with nothing and `App` simply does not
            get them — which is exactly right, since there is no tier to leave. */}
        {(guestNavigation) => <App {...guestNavigation} />}
      </AuthGate>
    </AuthProvider>
  </StrictMode>,
)
