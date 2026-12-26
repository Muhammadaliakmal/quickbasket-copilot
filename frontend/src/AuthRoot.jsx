import { ClerkProvider, SignIn, useAuth } from '@clerk/react'
import App from './App.jsx'
import CustomerChatLink from './components/CustomerChatLink'

const CLERK_KEY = (import.meta.env.VITE_CLERK_PUBLISHABLE_KEY || '').trim()

function ClerkGate() {
  const { isLoaded, isSignedIn, getToken, signOut } = useAuth()

  if (!isLoaded) {
    return (
      <main className="auth-screen">
        <p className="auth-loading">Checking your staff session…</p>
      </main>
    )
  }

  if (!isSignedIn) {
    return (
      <main className="auth-screen">
        <div className="auth-card">
          <div className="brand-mark" aria-hidden="true">
            QB
          </div>
          <h1>QuickBasket Copilot</h1>
          <p>Sign in with your staff account to open the support desk.</p>
          <p><CustomerChatLink /></p>
          <SignIn routing="hash" />
        </div>
      </main>
    )
  }

  return <App getToken={getToken} onSignOut={signOut} />
}

export default function AuthRoot() {
  if (!CLERK_KEY) {
    return <App />
  }
  return (
    <ClerkProvider publishableKey={CLERK_KEY}>
      <ClerkGate />
    </ClerkProvider>
  )
}
