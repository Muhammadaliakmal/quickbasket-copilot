import { useEffect, useRef, useState } from 'react'
import { sendDecisions, sendMessage } from './api'
import ApprovalCard from './components/ApprovalCard'
import CustomerChatLink from './components/CustomerChatLink'
import Message from './components/Message'
import StaffPanel from './components/StaffPanel'
import './App.css'

const SUGGESTIONS = [
  'Where is my order QB-1005?',
  'Do you have basmati rice? What is the price?',
  'The milk in order QB-1001 was spoiled, I want my money back',
  'The kettle from QB-1003 gave a shock and there was smoke!',
]

const EMPTY_REPLY =
  'Sorry, I could not put an answer together. Would you like me to create a ticket for a staff member to follow up?'

function App({ getToken = null, onSignOut = null }) {
  const [messages, setMessages] = useState([])
  const [threadId, setThreadId] = useState(null)
  const [pending, setPending] = useState(null)
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [staffOpen, setStaffOpen] = useState(false)
  const [staffRefresh, setStaffRefresh] = useState(0)
  const [approvalVersion, setApprovalVersion] = useState(0)

  const nextId = useRef(0)
  const messagesEndRef = useRef(null)
  const inputRef = useRef(null)

  function makeId() {
    nextId.current += 1
    return `message-${nextId.current}`
  }

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, pending, busy])

  function applyTurn(data) {
    const tools = data.tool_steps || []
    const actions = data.pending_approval?.actions || []
    if (data.reply) {
      setMessages((previous) => [
        ...previous,
        { id: makeId(), role: 'assistant', content: data.reply, tools },
      ])
    } else if (actions.length === 0) {
      setMessages((previous) => [
        ...previous,
        { id: makeId(), role: 'assistant', content: EMPTY_REPLY, tools },
      ])
    }
    if (actions.length > 0) {
      setApprovalVersion((value) => value + 1)
      setPending(actions)
    } else {
      setPending(null)
    }
  }

  async function submitMessage(text) {
    const trimmed = text.trim()
    if (!trimmed || busy || pending) {
      return
    }
    setBusy(true)
    setError('')
    setInput('')
    setMessages((previous) => [
      ...previous,
      { id: makeId(), role: 'user', content: trimmed, tools: [] },
    ])
    try {
      const data = await sendMessage(threadId, trimmed, getToken)
      setThreadId(data.thread_id)
      applyTurn(data)
      setStaffRefresh((value) => value + 1)
    } catch (err) {
      setError(err.message || 'Something went wrong. Please try again.')
    } finally {
      setBusy(false)
      inputRef.current?.focus()
    }
  }

  async function submitDecision(decisions) {
    if (!threadId || !pending || busy) {
      return
    }
    setBusy(true)
    setError('')
    try {
      const data = await sendDecisions(threadId, decisions, getToken)
      applyTurn(data)
      setStaffRefresh((value) => value + 1)
    } catch (err) {
      setError(err.message || 'Could not submit the decision. Please try again.')
    } finally {
      setBusy(false)
      inputRef.current?.focus()
    }
  }

  function startNewChat() {
    if (busy) {
      return
    }
    setThreadId(null)
    setMessages([])
    setPending(null)
    setInput('')
    setError('')
    inputRef.current?.focus()
  }

  function handleSubmit(event) {
    event.preventDefault()
    submitMessage(input)
  }

  function handleKeyDown(event) {
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault()
      submitMessage(input)
    }
  }

  const locked = busy || Boolean(pending)
  const tooLong = input.length > 1000

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">
            QB
          </span>
          <div>
            <h1>QuickBasket Copilot</h1>
            <p>Customer care workspace</p>
          </div>
        </div>
        <div className="topbar-actions">
          <button
            type="button"
            className="btn ghost"
            onClick={startNewChat}
            disabled={busy}
          >
            <span aria-hidden="true">＋</span> New conversation
          </button>
          <button
            type="button"
            className={`btn ghost ${staffOpen ? 'active' : ''}`}
            onClick={() => setStaffOpen((value) => !value)}
            aria-expanded={staffOpen}
          >
            <span aria-hidden="true">▤</span> Activity
          </button>
          {onSignOut && (
            <button type="button" className="btn ghost" onClick={() => onSignOut()}>
              Sign out
            </button>
          )}
          <CustomerChatLink />
        </div>
      </header>

      <div className="workspace">
        <nav className="support-rail" aria-label="Support workspace">
          <div className="rail-section-label">WORKSPACE</div>
          <button className="rail-link selected" type="button" aria-current="page">
            <span className="rail-icon" aria-hidden="true">▣</span><span>Copilot</span><span className="rail-indicator" />
          </button>
          <button className={`rail-link ${staffOpen ? 'selected' : ''}`} type="button" onClick={() => setStaffOpen((value) => !value)} aria-expanded={staffOpen}>
            <span className="rail-icon" aria-hidden="true">▤</span><span>Activity &amp; logs</span>
          </button>
          <div className="rail-divider" />
          <div className="rail-section-label">QUICK ACTIONS</div>
          <button className="rail-action" type="button" onClick={startNewChat} disabled={busy}>
            <span aria-hidden="true">＋</span> Start a new chat
          </button>
          <div className="rail-spacer" />
          <div className="rail-security">
            <span className="security-icon" aria-hidden="true">✓</span>
            <strong>Protected workspace</strong>
            <p>Personal details are masked. Refunds always wait for staff approval.</p>
          </div>
        </nav>
        <main className="chat-panel">
          <div className="conversation-bar">
            <div className="conversation-context">
              <span className="eyebrow">SUPPORT DESK <span className="status-dot" aria-hidden="true" /></span>
              <strong>{threadId ? `Conversation ${threadId.slice(0, 8)}` : 'New conversation'}</strong>
            </div>
          </div>
          <div className="messages" aria-live="polite">
            {messages.length === 0 && (
              <div className="empty-state">
                <div className="welcome-kicker"><span className="welcome-spark" aria-hidden="true">✳</span> QUICKBASKET SUPPORT</div>
                <h2>How can we help<br />your customer today?</h2>
                <p>
                  Get a clear, policy-aware answer for orders, products, delivery and refunds.
                </p>
                <div className="suggestion-heading">START WITH A COMMON REQUEST</div>
                <div className="suggestions">
                  {SUGGESTIONS.map((suggestion, index) => (
                    <button
                      type="button"
                      className="suggestion"
                      key={suggestion}
                      disabled={locked}
                      onClick={() => submitMessage(suggestion)}
                    >
                      <span className="suggestion-icon" aria-hidden="true">{['↗', '⌕', '↺', '!'][index]}</span>
                      <span>{suggestion}</span>
                      <span className="suggestion-arrow" aria-hidden="true">→</span>
                    </button>
                  ))}
                </div>
              </div>
            )}

            {messages.map((message) => (
              <Message message={message} key={message.id} />
            ))}

            {busy && (
              <div className="message-row assistant">
                <span className="avatar" aria-hidden="true">
                  QB
                </span>
                <div className="bubble typing" role="status" aria-label="Copilot is preparing a response">
                  <span />
                  <span />
                  <span />
                  <small>Checking the right details…</small>
                </div>
              </div>
            )}

            <div ref={messagesEndRef} />
          </div>

          {pending && (
            <ApprovalCard
              key={approvalVersion}
              actions={pending}
              busy={busy}
              onSubmit={submitDecision}
            />
          )}

          {error && (
            <div className="error-banner" role="alert">
              <span>{error}</span>
              <button
                type="button"
                className="icon-btn"
                onClick={() => setError('')}
                aria-label="Dismiss error"
              >
                ×
              </button>
            </div>
          )}

          <form className="composer" onSubmit={handleSubmit}>
            <label className="sr-only" htmlFor="message-input">
              Message to the copilot
            </label>
            <textarea
              id="message-input"
              ref={inputRef}
              rows={1}
              value={input}
              maxLength={4000}
              placeholder={
                pending
                  ? 'Approve or reject the refund above to continue…'
                  : 'Ask about an order, product, delivery or refund…'
              }
              disabled={locked}
              onChange={(event) => setInput(event.target.value)}
              onKeyDown={handleKeyDown}
            />
            <button
              type="submit"
              className="btn primary send-btn"
              disabled={locked || !input.trim()}
            >
              Send <span aria-hidden="true">↑</span>
            </button>
          </form>
          <p className={`composer-hint ${tooLong ? 'warn' : ''}`}>
            {pending
              ? 'A refund is waiting for your decision. The chat continues after you approve or reject it.'
              : tooLong
                ? `${input.length}/1000 — messages longer than 1,000 characters will be blocked by the safety guardrail.`
                : 'Enter to send · Shift+Enter for a new line · Refunds always need staff approval.'}
          </p>
        </main>

        {staffOpen && (
          <button
            type="button"
            className="staff-backdrop"
            aria-label="Close staff panel"
            onClick={() => setStaffOpen(false)}
          />
        )}
        <StaffPanel
          open={staffOpen}
          refreshKey={staffRefresh}
          onClose={() => setStaffOpen(false)}
          getToken={getToken}
        />
      </div>
    </div>
  )
}

export default App
