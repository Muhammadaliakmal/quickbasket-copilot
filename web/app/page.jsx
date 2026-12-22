"use client";

import { useEffect, useRef, useState } from "react";

/** Storage key for the customer session; the token is never displayed (A2). */
const SESSION_KEY = "qb_customer_session";
/** W6: this exact message triggers the backend handover (`asked_for_human`). */
const TALK_TO_PERSON_MESSAGE = "I want to talk to a person.";

let messageCounter = 0;

/**
 * Make a unique local chat ID so "New chat" starts a fresh thread (W7).
 *
 * @returns {string} A new chat ID.
 */
function newChatId() {
  if (
    typeof window !== "undefined" &&
    window.crypto &&
    typeof window.crypto.randomUUID === "function"
  ) {
    return "chat-" + window.crypto.randomUUID();
  }
  return "chat-" + Date.now() + "-" + Math.random().toString(16).slice(2);
}

/**
 * Make a unique React key for one shown message.
 *
 * @returns {string} A unique message ID.
 */
function nextMessageId() {
  messageCounter += 1;
  return "msg-" + Date.now() + "-" + messageCounter;
}

/**
 * Read a JSON response body, falling back to an empty object.
 *
 * @param {Response} response Fetch response.
 * @returns {Promise<object>} Parsed JSON body.
 */
async function readJson(response) {
  try {
    return await response.json();
  } catch {
    return {};
  }
}

/**
 * Customer chat page: login, conversation, sources, ticket notes, My tickets
 * and the Talk to a person, New chat and Log out actions (W1-W8).
 *
 * @returns {JSX.Element} The customer chat interface.
 */
export default function CustomerChatPage() {
  const [session, setSession] = useState(null);
  const [chatId, setChatId] = useState(newChatId);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [customerId, setCustomerId] = useState("");
  const [last4, setLast4] = useState("");
  const [loginError, setLoginError] = useState("");
  const [loginBusy, setLoginBusy] = useState(false);
  const [chatError, setChatError] = useState("");
  const [ticketsOpen, setTicketsOpen] = useState(false);
  const [tickets, setTickets] = useState([]);
  const [ticketsLoaded, setTicketsLoaded] = useState(false);
  const [ticketsLoading, setTicketsLoading] = useState(false);
  const [ticketsError, setTicketsError] = useState("");
  const endRef = useRef(null);
  const inputRef = useRef(null);
  const activeSession = useRef(null);

  // Restore a session for this browser tab after a reload (W7).
  useEffect(() => {
    try {
      const raw = window.sessionStorage.getItem(SESSION_KEY);
      if (!raw) return;
      const data = JSON.parse(raw);
      if (!data || !data.token || !data.customerId) return;
      const restored = {
        token: data.token,
        customerId: data.customerId,
        name: data.name || data.customerId,
      };
      activeSession.current = restored;
      setSession(restored);
      setMessages([
        {
          id: nextMessageId(),
          role: "system",
          text: "Welcome back, " + restored.name + ".",
        },
      ]);
    } catch {
      /* storage can be disabled; the user can simply log in again */
    }
  }, []);

  // Keep the newest message in view in the scrollable conversation.
  useEffect(() => {
    if (endRef.current) {
      endRef.current.scrollIntoView({ block: "end" });
    }
  }, [messages, busy]);

  /**
   * Forget the local session and show the login screen (W7/A2).
   *
   * @param {string} message Optional login error to display.
   */
  function goToLogin(message) {
    activeSession.current = null;
    try {
      window.sessionStorage.removeItem(SESSION_KEY);
    } catch {
      /* ignore disabled storage */
    }
    setSession(null);
    setChatId(newChatId());
    setMessages([]);
    setInput("");
    setChatError("");
    setTicketsOpen(false);
    setTickets([]);
    setTicketsLoaded(false);
    setTicketsError("");
    setTicketsLoading(false);
    setBusy(false);
    setLast4("");
    setLoginError(message || "");
  }

  /**
   * W1/A1: log in with customer ID and last 4 phone digits.
   *
   * @param {React.FormEvent<HTMLFormElement>} event Form submit event.
   */
  async function handleLogin(event) {
    event.preventDefault();
    setLoginError("");
    const id = customerId.trim().toUpperCase();
    const digits = last4.trim();
    if (!id || !digits) {
      setLoginError(
        "Enter your customer ID and the last 4 digits of your phone."
      );
      return;
    }
    setLoginBusy(true);
    try {
      const response = await fetch("/api/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ customer_id: id, last4: digits }),
      });
      const data = await readJson(response);
      if (!response.ok) {
        setLoginError(data.detail || "Wrong customer ID or digits.");
        return;
      }
      const nextSession = {
        token: data.token,
        customerId: data.customer_id,
        name: data.name || data.customer_id,
      };
      try {
        window.sessionStorage.setItem(SESSION_KEY, JSON.stringify(nextSession));
      } catch {
        /* the in-memory session still works */
      }
      activeSession.current = nextSession;
      setSession(nextSession);
      setChatId(newChatId());
      setMessages([
        {
          id: nextMessageId(),
          role: "assistant",
          text:
            "Hi " +
            nextSession.name +
            "! Ask me about your orders, delivery, refunds or our help pages.",
        },
      ]);
      setChatError("");
      setTicketsOpen(false);
      setTickets([]);
      setTicketsLoaded(false);
      setLast4("");
      setTimeout(() => {
        if (inputRef.current) inputRef.current.focus();
      }, 0);
    } catch {
      setLoginError("Could not reach QuickBasket. Please try again.");
    } finally {
      setLoginBusy(false);
    }
  }

  /**
   * W2/A8/A9: send one message and show the reply, sources and ticket note.
   *
   * @param {string} rawText Text to send.
   */
  async function sendMessage(rawText) {
    const message = String(rawText || "").trim();
    if (!message || busy || !session) return;
    setChatError("");
    setMessages((previous) => [
      ...previous,
      { id: nextMessageId(), role: "user", text: message },
    ]);
    setInput("");
    setBusy(true);
    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: {
          Authorization: "Bearer " + session.token,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ chat_id: chatId, message }),
      });
      const data = await readJson(response);
      if (activeSession.current !== session) return;
      if (response.status === 401) {
        goToLogin("Your session has ended. Please log in again.");
        return;
      }
      if (!response.ok) {
        setChatError(
          data.detail || "Something went wrong. Please try again."
        );
        return;
      }
      setMessages((previous) => [
        ...previous,
        {
          id: nextMessageId(),
          role: "assistant",
          text: data.reply || "",
          sources: Array.isArray(data.sources) ? data.sources : [],
          ticket:
            data.ticket && data.ticket.ticket_id ? data.ticket : null,
        },
      ]);
    } catch {
      if (activeSession.current !== session) return;
      setChatError(
        "Could not reach QuickBasket. Check your connection and try again."
      );
    } finally {
      if (activeSession.current === session) {
        setBusy(false);
        setTimeout(() => {
          if (inputRef.current) inputRef.current.focus();
        }, 0);
      }
    }
  }

  /**
   * Submit the message box (W2).
   *
   * @param {React.FormEvent<HTMLFormElement>} event Form submit event.
   */
  function handleChatSubmit(event) {
    event.preventDefault();
    sendMessage(input);
  }

  /**
   * Enter sends; Shift+Enter adds a new line (W2).
   *
   * @param {React.KeyboardEvent<HTMLTextAreaElement>} event Key event.
   */
  function handleKeyDown(event) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      sendMessage(input);
    }
  }

  /** W6: ask for a person with the phrase the backend detects. */
  function handleTalkToPerson() {
    sendMessage(TALK_TO_PERSON_MESSAGE);
  }

  /** W7: start a fresh chat thread and clear the shown conversation. */
  function handleNewChat() {
    if (busy) return;
    setChatId(newChatId());
    setInput("");
    setChatError("");
    setMessages([
      { id: nextMessageId(), role: "system", text: "New chat started." },
    ]);
    setTimeout(() => {
      if (inputRef.current) inputRef.current.focus();
    }, 0);
  }

  /** W7/A2: forget the session locally and end it on the backend. */
  async function handleLogout() {
    const token = session ? session.token : null;
    goToLogin("");
    if (!token) return;
    try {
      await fetch("/api/logout", {
        method: "POST",
        headers: { Authorization: "Bearer " + token },
      });
    } catch {
      /* the local session is already forgotten */
    }
  }

  /** W5/T10: load and show only this customer's tickets. */
  async function handleMyTickets() {
    if (!session || ticketsLoading) return;
    setTicketsOpen(true);
    setTicketsLoading(true);
    setTicketsError("");
    setChatError("");
    try {
      const response = await fetch("/api/tickets", {
        headers: { Authorization: "Bearer " + session.token },
      });
      const data = await readJson(response);
      if (activeSession.current !== session) return;
      if (response.status === 401) {
        goToLogin("Your session has ended. Please log in again.");
        return;
      }
      if (!response.ok) {
        setTicketsError(data.detail || "Could not load your tickets.");
        return;
      }
      setTickets(Array.isArray(data.tickets) ? data.tickets : []);
      setTicketsLoaded(true);
    } catch {
      if (activeSession.current !== session) return;
      setTicketsError("Could not reach QuickBasket to load your tickets.");
    } finally {
      if (activeSession.current === session) setTicketsLoading(false);
    }
  }

  return (
    <main className="app">
      <header className="topbar">
        <div className="brand">
          <span className="logo" aria-hidden="true">
            QB
          </span>
          <div>
            <h1>QuickBasket</h1>
            <p className="subtitle">Customer Assistant</p>
          </div>
        </div>
        {session ? (
          <div id="session-actions" className="actions">
            <span id="customer-name" className="customer-name">
              {session.name}
            </span>
            <button
              type="button"
              id="my-tickets-btn"
              className="btn ghost"
              onClick={handleMyTickets}
              disabled={ticketsLoading}
            >
              My tickets
            </button>
            <button
              type="button"
              id="human-btn"
              className="btn ghost"
              onClick={handleTalkToPerson}
              disabled={busy}
            >
              Talk to a person
            </button>
            <button
              type="button"
              id="new-chat-btn"
              className="btn ghost"
              onClick={handleNewChat}
              disabled={busy}
            >
              New chat
            </button>
            <button
              type="button"
              id="logout-btn"
              className="btn ghost"
              onClick={handleLogout}
            >
              Log out
            </button>
          </div>
        ) : null}
      </header>

      {!session ? (
        <section
          id="login-view"
          className="panel login-panel"
          aria-labelledby="login-title"
        >
          <h2 id="login-title">Log in</h2>
          <p className="hint">
            Enter your customer ID and the last 4 digits of your phone number.
          </p>
          <form id="login-form" autoComplete="off" onSubmit={handleLogin}>
            <label htmlFor="customer-id">Customer ID</label>
            <input
              id="customer-id"
              name="customer_id"
              type="text"
              placeholder="C-101"
              maxLength={20}
              required
              autoCapitalize="characters"
              value={customerId}
              onChange={(event) => setCustomerId(event.target.value)}
            />
            <label htmlFor="last4">Last 4 digits of phone</label>
            <input
              id="last4"
              name="last4"
              type="text"
              inputMode="numeric"
              pattern="[0-9]*"
              placeholder="4567"
              maxLength={4}
              required
              value={last4}
              onChange={(event) => setLast4(event.target.value)}
            />
            <button
              type="submit"
              id="login-btn"
              className="btn primary"
              disabled={loginBusy}
            >
              {loginBusy ? "Logging in…" : "Log in"}
            </button>
          </form>
          {loginError ? (
            <p id="login-error" className="error" role="alert">
              {loginError}
            </p>
          ) : null}
        </section>
      ) : (
        <>
          {ticketsOpen ? (
            <section
              id="tickets-view"
              className="panel tickets-panel"
              aria-labelledby="tickets-title"
            >
              <div className="tickets-head">
                <h2 id="tickets-title">My tickets</h2>
                <button
                  type="button"
                  id="close-tickets-btn"
                  className="btn ghost"
                  onClick={() => setTicketsOpen(false)}
                >
                  Close
                </button>
              </div>
              {ticketsLoading ? (
                <p className="hint">Loading tickets…</p>
              ) : null}
              {ticketsError ? (
                <p className="error" role="alert">
                  {ticketsError}
                </p>
              ) : null}
              {!ticketsLoading && ticketsLoaded && tickets.length === 0 ? (
                <p id="tickets-empty" className="hint">
                  You have no tickets yet.
                </p>
              ) : null}
              <ul id="tickets-list" className="tickets-list">
                {tickets.map((ticket) => (
                  <li key={ticket.ticket_id} className="ticket-card">
                    <h3>{ticket.ticket_id || "Ticket"}</h3>
                    <p className="ticket-status">
                      Status: {ticket.status || ""}
                    </p>
                    <p>{ticket.summary || ""}</p>
                    {ticket.order_id ? (
                      <p>Order: {ticket.order_id}</p>
                    ) : null}
                    {ticket.staff_reply ? (
                      <p className="staff-reply">
                        Our team: {ticket.staff_reply}
                      </p>
                    ) : null}
                  </li>
                ))}
              </ul>
            </section>
          ) : null}

          <section id="chat-view" className="panel chat-panel">
            <div id="messages" className="messages" aria-live="polite">
              {messages.map((message) => (
                <div
                  key={message.id}
                  className={"message " + message.role}
                >
                  {message.text}
                  {message.sources && message.sources.length > 0 ? (
                    <div className="sources">
                      <span>Sources:</span>
                      {message.sources.map((source, index) => (
                        <span key={index}>From: {source}</span>
                      ))}
                    </div>
                  ) : null}
                  {message.ticket ? (
                    <div className="ticket-note">
                      Ticket {message.ticket.ticket_id} ·{" "}
                      {message.ticket.status}
                    </div>
                  ) : null}
                </div>
              ))}
              <div ref={endRef} />
            </div>
            {busy ? (
              <p id="typing-note" className="typing" aria-live="polite">
                typing…
              </p>
            ) : null}
            {chatError ? (
              <p id="chat-error" className="error" role="alert">
                {chatError}
              </p>
            ) : null}
            <form id="chat-form" className="composer" onSubmit={handleChatSubmit}>
              <label className="sr-only" htmlFor="message-input">
                Message
              </label>
              <textarea
                id="message-input"
                ref={inputRef}
                rows={1}
                maxLength={1000}
                placeholder="Ask about orders, delivery, refunds…"
                required
                value={input}
                onChange={(event) => setInput(event.target.value)}
                onKeyDown={handleKeyDown}
                disabled={busy}
              />
              <button
                type="submit"
                id="send-btn"
                className="btn primary"
                disabled={busy}
              >
                {busy ? "Sending…" : "Send"}
              </button>
            </form>
          </section>
        </>
      )}
    </main>
  );
}
