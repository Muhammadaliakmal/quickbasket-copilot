"""FastAPI backend for the QuickBasket support copilot (Phase 1 staff API + Phase 2 customer API).

Phase 1 routes expose the staff agent, store, logs and refund approvals.
Phase 2 adds the customer website API: login with customer ID and last 4
phone digits, customer chat, logout, health and "my tickets". Guardrails,
masking and money rules stay in `customer_agent.py`, `tickets.py`, `safety.py`
and `store.py`; this module only connects HTTP to them. Models, embeddings,
Pinecone and SQLite are built lazily through the settings or injected as fakes
(tests never need a key or the network).

Run the Phase 2 backend with:
    uv run uvicorn copilot.api:create_app --factory --reload
"""
import json
import os
import secrets
import sqlite3
import tempfile
import threading
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage
from langgraph.types import Command
from pydantic import BaseModel, Field

from copilot.auth import AuthError, build_clerk_verifier
from copilot.cli import DEFAULT_LOG_PATH, format_log_line
from copilot.hosted_state import HostedRequests, StateFiles, configured_blob_state
from copilot.logs import log_event, summarize_logs
from copilot.safety import mask_pii

# R28/A11: the same friendly apology when a run breaks, offering a ticket.
_APOLOGY = (
    "Copilot: Sorry, something went wrong on my side. Would you like me to "
    "create a ticket for a staff member to follow up?"
)
_CUSTOMER_APOLOGY = (
    "Sorry, something went wrong on our side. Please try again, or ask me to "
    "create a ticket so our team can help you."
)
# G8: default rejection reason when staff leave the reason blank.
_REJECT_REASON = "Rejected by staff"
# API hygiene: message size cap (the G1 guardrail still handles > 1,000) and
# how many recent log lines a client may ask for.
_MAX_MESSAGE_CHARS = 20000
_MAX_LOG_LINES = 200
# G15: each customer may send at most this many chat messages in 10 minutes.
_MESSAGE_WINDOW_SECONDS = 600
_DEFAULT_MAX_MESSAGES = 20
# G16: 5 wrong logins lock that customer ID for 10 minutes.
_LOGIN_MAX_FAILURES = 5
_LOGIN_WINDOW_SECONDS = 600
_LOCK_SECONDS = 600
# A1: the exact message for a wrong ID or wrong digits (same for both).
_BAD_LOGIN_DETAIL = "Wrong customer ID or digits."
# T9: the reply ending when a ticket was created or found.
_TICKET_REPLY_ENDING = "Our team replies within 24 hours."
# Bonus: built frontend folder served at / for a single-service deployment.
_DEFAULT_STATIC_DIR = Path(__file__).resolve().parent.parent / "frontend" / "dist"
# Phase 2: the Next.js customer web chat lives in web/ and proxies /api to
# this backend. `static_dir` can also serve a built static folder at `/`.
_WEB_CHAT_OUT_DIR = Path(__file__).resolve().parent.parent / "web" / "out"
_DEFAULT_FRONTEND_ORIGINS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)


class ChatRequest(BaseModel):
    """One chat message.

    Phase 1 staff requests send `message` and optional `thread_id`. Phase 2
    customer requests also send `chat_id`; when `chat_id` is present the route
    uses the customer session token and the customer assistant.
    """

    message: str = Field(max_length=_MAX_MESSAGE_CHARS)
    thread_id: str | None = Field(default=None, max_length=64)
    chat_id: str | None = Field(default=None, max_length=200)


class LoginRequest(BaseModel):
    """Customer login: customer ID and the last 4 phone digits (A1)."""

    customer_id: str = Field(max_length=64)
    last4: str = Field(max_length=16)


class Decision(BaseModel):
    """One staff decision on a pending refund (approve, or reject with a reason)."""

    type: Literal["approve", "reject"]
    message: str | None = Field(default=None, max_length=500)


class ApprovalRequest(BaseModel):
    """Staff decisions for every refund waiting in one chat (batched mode, G8)."""

    decisions: list[Decision]


def _allowed_origins(frontend_origin: str | None = None) -> list[str]:
    """Return the browser origins allowed to call the API (A10).

    `FRONTEND_ORIGINS` keeps the Phase 1 staff frontend addresses, the
    Phase 2 `frontend_origin` argument or `FRONTEND_ORIGIN` setting adds the
    customer website, and `EXTRA_FRONTEND_ORIGINS` can add separate deployment aliases.
    """
    origins: list[str] = []
    for raw in (
        os.getenv("FRONTEND_ORIGINS", ""),
        os.getenv("FRONTEND_ORIGIN", ""),
        os.getenv("EXTRA_FRONTEND_ORIGINS", ""),
        frontend_origin or "",
    ):
        for item in str(raw).split(","):
            origin = item.strip().rstrip("/")
            if origin and origin not in origins:
                origins.append(origin)
    for origin in _DEFAULT_FRONTEND_ORIGINS:
        if origin not in origins:
            origins.append(origin)
    return origins


def _bearer_token(authorization: str | None) -> str | None:
    """Return the bearer token from an Authorization header, or None (A2)."""
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return None
    return token.strip()


def _db_path() -> str:
    """Return the SQLite file path from the DB_PATH setting (T1, X3)."""
    from copilot.tickets import db_path_from_settings

    return db_path_from_settings()


def _configured_max_messages(override: int | None = None) -> int:
    """Return the G15 per-10-minute message limit from the argument or settings."""
    if override is not None:
        return max(1, int(override))
    raw = os.getenv("MAX_MESSAGES_PER_10_MIN", "").strip()
    try:
        value = int(raw) if raw else _DEFAULT_MAX_MESSAGES
    except ValueError:
        value = _DEFAULT_MAX_MESSAGES
    return value if value > 0 else _DEFAULT_MAX_MESSAGES


def _mask_deep(value: Any) -> Any:
    """Apply the R5 labels to every string, also inside dicts and lists (R5, G8)."""
    if isinstance(value, str):
        return mask_pii(value)
    if isinstance(value, dict):
        return {key: _mask_deep(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_mask_deep(item) for item in value]
    return value


def _message_text(message: Any) -> str:
    """Plain text of a LangChain message; content blocks are joined together."""
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return " ".join(parts)
    return str(content or "")


def _last_reply(messages: list[Any]) -> str | None:
    """Newest non-empty AI reply text in the conversation, or None."""
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text_value = _message_text(message)
            if text_value.strip():
                return text_value
    return None


def _tool_steps_from_chunk(chunk: Any, shown_ids: set[str]) -> list[dict[str, Any]]:
    """Read tool-call steps out of one `stream_mode="updates"` chunk (R27).

    Only AI messages that request tools produce a step; each call id is shown
    once and its inputs are masked with the R5 labels before leaving the API.
    """
    steps: list[dict[str, Any]] = []
    if not isinstance(chunk, dict):
        return steps
    for value in chunk.values():
        if not isinstance(value, dict):
            continue
        messages = value.get("messages")
        if not isinstance(messages, list):
            continue
        for message in messages:
            if not isinstance(message, AIMessage):
                continue
            for call in message.tool_calls or []:
                call_id = call.get("id") or ""
                if call_id and call_id in shown_ids:
                    continue
                if call_id:
                    shown_ids.add(call_id)
                steps.append({
                    "name": str(call.get("name", "")),
                    "args": _mask_deep(call.get("args", {})),
                })
    return steps


def _pending_actions(state: Any) -> list[dict[str, Any]]:
    """Refund approval requests waiting in an agent state, with masked details (G8)."""
    actions: list[dict[str, Any]] = []
    for pending in getattr(state, "interrupts", ()) or ():
        value = getattr(pending, "value", None)
        requests = value.get("action_requests") if isinstance(value, dict) else None
        if not isinstance(requests, list):
            continue
        for item in requests:
            if not isinstance(item, dict):
                continue
            action: dict[str, Any] = {
                "name": str(item.get("name", "issue_refund")),
                "args": _mask_deep(item.get("args", {})),
            }
            description = item.get("description")
            if isinstance(description, str) and description.strip():
                action["description"] = mask_pii(description)
            actions.append(action)
    return actions


def create_app(
    model: Any = None,
    store: Any = None,
    desk: Any = None,
    search: Any = None,
    customers: dict[str, dict[str, Any]] | None = None,
    log_path: str | Path = DEFAULT_LOG_PATH,
    frontend_origin: str | None = None,
    max_messages: int | None = None,
    static_dir: str | Path | None = None,
    token_verifier: Callable[[str], dict[str, Any]] | None = None,
    require_auth: bool | None = None,
    *,
    _state_files: StateFiles | None = None,
) -> FastAPI:
    """Build the FastAPI app around one staff API and one customer assistant.

    Phase 1 staff routes (`/api/chat` without `chat_id`, approvals, logs,
    staff overview) and Phase 2 customer routes (`/api/login`, `/api/logout`,
    `/api/tickets`, `/api/chat` with `chat_id`) share this app.

    Args:
        model: chat model to use; `None` creates the real one with
            `copilot.config.get_model()` on the first chat request (never at
            import time and never for tests that pass the fake model, R29).
        store: `Store` shared by the chats; `None` builds one with `DB_PATH`.
        desk: `TicketDesk` for customer tickets; `None` opens `DB_PATH`.
        search: `HelpSearch` for the help center; `None` builds one from the
            embedding and Pinecone settings on first customer chat.
        customers: customer dict from `load_customers`; `None` loads the file.
        log_path: JSON Lines log file written by the agents and API;
            defaults to `logs/copilot.jsonl` (scratch storage on Vercel).
        frontend_origin: browser origin allowed to call the API (A10);
            `FRONTEND_ORIGIN` is also read from the settings.
        max_messages: G15 chat-message limit per 10 minutes; `None` reads
            `MAX_MESSAGES_PER_10_MIN` (default 20).
        static_dir: built web folder to serve at `/`; `None` serves a static
            `web/out` export when present, otherwise `frontend/dist` when it
            exists (the Next.js customer chat runs on its own port 3000).
        token_verifier: optional staff bearer-token verifier injected by tests;
            when omitted, `CLERK_ISSUER` turns on Clerk verification.
        require_auth: explicitly turn staff bearer auth on or off; `None`
            enables it when `CLERK_ISSUER` is set or a `token_verifier` is passed.
    """
    if _state_files is not None:
        log_path = _state_files.log
    elif log_path is None:
        log_path = DEFAULT_LOG_PATH
    if os.getenv("VERCEL") == "1" and Path(log_path) == Path(DEFAULT_LOG_PATH):
        # Vercel mounts the application bundle read-only.
        log_path = Path(tempfile.gettempdir()) / DEFAULT_LOG_PATH

    if require_auth is None:
        require_auth = token_verifier is not None or bool(
            os.getenv("CLERK_ISSUER", "").strip()
        )
    if require_auth and token_verifier is None:
        token_verifier = build_clerk_verifier()
    if not require_auth:
        token_verifier = None

    max_messages_value = _configured_max_messages(max_messages)
    runtime: dict[str, Any] = {
        "agent": None,
        "store": store,
        "model": model,
        "customer_agent": None,
        "desk": desk,
        "search": search,
        "customers": customers,
        "sessions": {},
        "login_failures": {},
        "locked_until": {},
        "message_times": {},
    }
    session_keys = ("sessions", "login_failures", "locked_until", "message_times")
    if _state_files is not None and _state_files.sessions.is_file():
        session_data = json.loads(_state_files.sessions.read_text(encoding="utf-8"))
        runtime.update({key: session_data[key] for key in session_keys})
        for key in ("login_failures", "message_times"):
            runtime[key] = {customer: deque(times) for customer, times in runtime[key].items()}
    lock = threading.Lock()
    checkpoint_connections: list[sqlite3.Connection] = []
    database = _state_files.database if _state_files is not None else None

    def checkpointer(*, customer: bool) -> Any:
        """Create a request-scoped SQLite saver for hosted chat turns and approvals."""
        if _state_files is None:
            return None
        from langgraph.checkpoint.sqlite import SqliteSaver

        connection = sqlite3.connect(_state_files.checkpoint(customer=customer), check_same_thread=False)
        checkpoint_connections.append(connection)
        return SqliteSaver(connection)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        """Release the app's own SQLite and search clients on shutdown."""
        try:
            yield
        finally:
            for connection in checkpoint_connections:
                connection.close()
            if store is None and runtime["store"] is not None:
                runtime["store"].close()
                runtime["store"] = runtime["agent"] = runtime["customer_agent"] = None
            if desk is None and runtime["desk"] is not None:
                runtime["desk"].close()
                runtime["desk"] = runtime["customer_agent"] = None
            if search is None and runtime["search"] is not None:
                runtime["search"].client.close()
                runtime["search"] = runtime["customer_agent"] = None
            if _state_files is not None:
                session_data = {key: runtime[key] for key in session_keys}
                _state_files.sessions.write_text(
                    json.dumps(session_data, default=list, sort_keys=True), encoding="utf-8"
                )

    app = FastAPI(title="QuickBasket Customer Assistant API", version="0.2.0", lifespan=lifespan)

    def current_staff(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        """Require a valid Clerk bearer token on protected API routes."""
        if not require_auth or token_verifier is None:
            return {}
        scheme, _, token = (authorization or "").partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            raise HTTPException(
                status_code=401,
                detail="Sign in required.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        try:
            return token_verifier(token.strip())
        except AuthError as exc:
            raise HTTPException(
                status_code=401,
                detail=str(exc) or "Invalid or expired session.",
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc

    def ensure_store() -> Any:
        """Return the shared store, building the DB-backed default on first use (X3)."""
        if runtime["store"] is None:
            from copilot.store import Store

            runtime["store"] = Store(db_path=database or _db_path())
        return runtime["store"]

    def ensure_agent() -> Any:
        """Return the staff agent, creating the model and graph on first chat use."""
        if runtime["agent"] is None:
            active_store = ensure_store()
            if runtime["model"] is None:
                from copilot.config import get_model

                runtime["model"] = get_model()
            from copilot.agent import build_agent

            runtime["agent"] = build_agent(
                runtime["model"], active_store, checkpointer=checkpointer(customer=False),
                log_path=log_path,
            )
        return runtime["agent"]

    def ensure_desk() -> Any:
        """Return the ticket desk, opening the SQLite DB_PATH on first use (T1)."""
        if runtime["desk"] is None:
            from copilot.tickets import TicketDesk

            runtime["desk"] = TicketDesk(db_path=database or _db_path())
        return runtime["desk"]

    def ensure_customers() -> dict[str, dict[str, Any]]:
        """Return the customer list, loading data/customers.json on first use."""
        if runtime["customers"] is None:
            from copilot.customer_agent import load_customers

            runtime["customers"] = load_customers()
        return runtime["customers"]

    def ensure_search() -> Any:
        """Return the help search, building it from the RAG settings on first use."""
        if runtime["search"] is None:
            from copilot.config import get_embeddings, get_help_namespace, get_vector_client
            from copilot.knowledge import HelpSearch

            collection = get_help_namespace()
            raw_min = os.getenv("MIN_SCORE", "").strip()
            try:
                min_score = float(raw_min) if raw_min else 0.6
            except ValueError:
                min_score = 0.6
            runtime["search"] = HelpSearch(
                get_vector_client(),
                get_embeddings(),
                collection=collection,
                min_score=min_score,
            )
        return runtime["search"]

    def ensure_customer_agent() -> Any:
        """Return the customer assistant, creating its model and graph on first use."""
        if runtime["customer_agent"] is None:
            active_store = ensure_store()
            active_desk = ensure_desk()
            active_search = ensure_search()
            active_customers = ensure_customers()
            if runtime["model"] is None:
                from copilot.config import get_model

                runtime["model"] = get_model()
            from copilot.customer_agent import build_customer_agent

            runtime["customer_agent"] = build_customer_agent(
                runtime["model"],
                active_store,
                active_desk,
                active_search,
                active_customers,
                checkpointer=checkpointer(customer=True),
                log_path=log_path,
            )
        return runtime["customer_agent"]

    def require_customer(authorization: str | None) -> str:
        """Return the signed-in customer ID for a valid session token or raise 401 (A2)."""
        token = _bearer_token(authorization)
        if token is None:
            raise HTTPException(status_code=401, detail="Sign in required.")
        with lock:
            customer_id = runtime["sessions"].get(sha256(token.encode()).hexdigest())
        if not customer_id:
            raise HTTPException(status_code=401, detail="Invalid or expired session.")
        return customer_id

    def check_message_rate(customer_id: str) -> None:
        """Enforce G15: at most `max_messages_value` messages per 10 minutes, else 429."""
        now = time.time()
        limited = False
        with lock:
            times = runtime["message_times"].setdefault(customer_id, deque())
            while times and now - times[0] >= _MESSAGE_WINDOW_SECONDS:
                times.popleft()
            if len(times) >= max_messages_value:
                limited = True
            else:
                times.append(now)
        if limited:
            log_event(
                log_path,
                "rate_limited",
                level="WARNING",
                customer_id=customer_id,
            )
            raise HTTPException(
                status_code=429,
                detail=(
                    "You have sent too many messages. Please wait a few minutes "
                    "and try again."
                ),
            )

    def stream_turn(agent: Any, payload: Any, config: dict[str, Any]) -> list[dict]:
        """Run one turn (new message or resume) and collect its tool steps."""
        shown_ids: set[str] = set()
        steps: list[dict[str, Any]] = []
        for chunk in agent.stream(payload, config, stream_mode="updates"):
            steps.extend(_tool_steps_from_chunk(chunk, shown_ids))
        return steps

    def turn_response(
        thread_id: str, state: Any, steps: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Build the JSON body for one finished or paused turn."""
        values = getattr(state, "values", None) or {}
        messages = list(values.get("messages", []))
        actions = _pending_actions(state)
        return {
            "thread_id": thread_id,
            "reply": mask_pii(_last_reply(messages)),
            "tool_steps": steps,
            "pending_approval": {"actions": actions} if actions else None,
        }

    def apology_response(thread_id: str, exc: Exception) -> dict[str, Any]:
        """R28: log an unexpected run error and answer with the apology, never a crash."""
        log_event(
            log_path,
            "error",
            thread_id=thread_id,
            where="chat",
            error=f"{type(exc).__name__}: {exc}",
        )
        return {
            "thread_id": thread_id,
            "reply": _APOLOGY,
            "tool_steps": [],
            "pending_approval": None,
        }

    @app.get("/api/health")
    def health() -> dict[str, str]:
        """Tell whether the API process is up (never touches the model or a key)."""
        return {"status": "ok"}

    @app.post("/api/login")
    def login(body: LoginRequest) -> dict[str, Any]:
        """Log a customer in with customer ID and last 4 phone digits (A1, A2, G16)."""
        customer_id = str(body.customer_id or "").strip()
        now = time.time()
        with lock:
            locked = runtime["locked_until"].get(customer_id, 0) > now
        if locked:
            log_event(
                log_path,
                "login",
                level="WARNING",
                customer_id=customer_id,
                ok=False,
            )
            raise HTTPException(
                status_code=429,
                detail="Too many wrong logins. This customer ID is locked for 10 minutes.",
            )
        try:
            active_customers = ensure_customers()
        except Exception as exc:
            log_event(
                log_path,
                "error",
                level="ERROR",
                customer_id=customer_id,
                where="login",
                error=f"{type(exc).__name__}: {exc}",
            )
            raise HTTPException(
                status_code=503, detail="Customer login is unavailable right now."
            ) from exc

        from copilot.customer_agent import check_login

        ok = check_login(active_customers, customer_id, body.last4)
        token: str | None = None
        name = ""
        with lock:
            if ok:
                runtime["login_failures"].pop(customer_id, None)
                runtime["locked_until"].pop(customer_id, None)
                token = secrets.token_urlsafe(32)
                runtime["sessions"][sha256(token.encode()).hexdigest()] = customer_id
                name = str((active_customers.get(customer_id) or {}).get("name", ""))
            else:
                failures = runtime["login_failures"].setdefault(customer_id, deque())
                while failures and now - failures[0] >= _LOGIN_WINDOW_SECONDS:
                    failures.popleft()
                failures.append(now)
                # G16: the 5th wrong login in the window locks this ID for 10 minutes.
                if len(failures) >= _LOGIN_MAX_FAILURES:
                    runtime["locked_until"][customer_id] = now + _LOCK_SECONDS
                    failures.clear()
        log_event(
            log_path,
            "login",
            level="INFO" if ok else "WARNING",
            customer_id=customer_id,
            ok=ok,
        )
        if not ok or token is None:
            raise HTTPException(status_code=401, detail=_BAD_LOGIN_DETAIL)
        return {"token": token, "customer_id": customer_id, "name": name}

    @app.post("/api/logout")
    def logout(authorization: str | None = Header(default=None)) -> dict[str, bool]:
        """End a customer session so its token stops working (A2, A10)."""
        token = _bearer_token(authorization)
        if token is None:
            raise HTTPException(status_code=401, detail="Sign in required.")
        with lock:
            if runtime["sessions"].pop(sha256(token.encode()).hexdigest(), None) is None:
                raise HTTPException(status_code=401, detail="Invalid or expired session.")
        return {"ok": True}

    @app.get("/api/tickets")
    def my_tickets(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        """Return only this customer's own tickets, with status and staff reply (T10)."""
        customer_id = require_customer(authorization)
        with lock:
            active_desk = ensure_desk()
        return {"tickets": active_desk.for_customer(customer_id)}

    def _customer_chat(body: ChatRequest, authorization: str | None) -> dict[str, Any]:
        """Run one customer message: handover check, assistant answer, ticket ending (A8-A12, T4, T8, T9)."""
        from copilot.customer_agent import chat_once, create_customer_ticket
        from copilot.tickets import detect_handover

        customer_id = require_customer(authorization)
        check_message_rate(customer_id)
        chat_id = body.chat_id or ""
        try:
            with lock:
                agent = ensure_customer_agent()
                active_desk = ensure_desk()
                active_customers = ensure_customers()
                active_model = runtime["model"]
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            log_event(
                log_path,
                "error",
                level="ERROR",
                customer_id=customer_id,
                where="customer_chat",
                error=f"{type(exc).__name__}: {exc}",
            )
            return {
                "chat_id": chat_id,
                "reply": _CUSTOMER_APOLOGY,
                "sources": [],
                "ticket": None,
            }

        before_ids = {ticket["ticket_id"] for ticket in active_desk.for_customer(customer_id)}

        # T4: detect_handover runs before the agent, so a safety/legal/person
        # request always gets a ticket even if the assistant's answer fails.
        handover_ticket: dict[str, str] | None = None
        reason = detect_handover(body.message)
        if reason is not None:
            try:
                created = create_customer_ticket(
                    active_desk,
                    active_model,
                    log_path,
                    customer_id,
                    reason,
                    body.message,
                    customers=active_customers,
                )
                if isinstance(created, dict) and created.get("ok"):
                    handover_ticket = {
                        "ticket_id": created["ticket_id"],
                        "status": created.get("status", "open"),
                    }
            except Exception as exc:
                log_event(
                    log_path,
                    "error",
                    level="ERROR",
                    customer_id=customer_id,
                    where="handover",
                    error=f"{type(exc).__name__}: {exc}",
                )

        try:
            result = chat_once(agent, customer_id, chat_id, body.message)
        except Exception as exc:  # A11: never crash the chat
            log_event(
                log_path,
                "error",
                level="ERROR",
                customer_id=customer_id,
                where="customer_chat",
                error=f"{type(exc).__name__}: {exc}",
            )
            result = {"reply": _CUSTOMER_APOLOGY, "sources": [], "ticket": None}

        ticket = handover_ticket or result.get("ticket")
        if ticket is None:
            after = active_desk.for_customer(customer_id)
            new_tickets = [item for item in after if item["ticket_id"] not in before_ids]
            if new_tickets:
                latest = new_tickets[-1]
                ticket = {
                    "ticket_id": latest["ticket_id"],
                    "status": latest["status"],
                }

        reply = mask_pii(result.get("reply") or _CUSTOMER_APOLOGY)
        if ticket:
            # T9: the reply ends with the ticket number, status and the 24-hour promise.
            suffix = (
                f"Ticket {ticket['ticket_id']} is {ticket['status']}. "
                f"{_TICKET_REPLY_ENDING}"
            )
            if suffix not in reply:
                reply = f"{reply.rstrip()}\n\n{suffix}"
        return {
            "chat_id": chat_id,
            "reply": reply,
            "sources": list(result.get("sources") or []),
            "ticket": ticket,
        }

    @app.post("/api/chat")
    def chat(
        body: ChatRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Chat with the customer assistant (`chat_id`) or the Phase 1 staff copilot.

        A body with `chat_id` uses the customer session token and the customer
        assistant (A8-A12). Without `chat_id` the Phase 1 staff route runs
        unchanged (staff Clerk auth when configured).
        """
        if body.chat_id is not None:
            return _customer_chat(body, authorization)
        current_staff(authorization)
        with lock:
            try:
                agent = ensure_agent()
            except RuntimeError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            thread_id = (body.thread_id or "").strip() or uuid.uuid4().hex
            config = {"configurable": {"thread_id": thread_id}}
            payload = {"messages": [{"role": "user", "content": body.message}]}
            try:
                steps = stream_turn(agent, payload, config)
                state = agent.get_state(config)
            except Exception as exc:  # R28: never crash the chat
                return apology_response(thread_id, exc)
            return turn_response(thread_id, state, steps)

    @app.post("/api/chat/{thread_id}/approval")
    def approval(
        thread_id: str,
        body: ApprovalRequest,
        _staff: dict[str, Any] = Depends(current_staff),
    ) -> dict[str, Any]:
        """Resume a paused refund with staff approve/reject decisions (G8)."""
        with lock:
            try:
                agent = ensure_agent()
            except RuntimeError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            config = {"configurable": {"thread_id": thread_id}}
            state = agent.get_state(config)
            actions = _pending_actions(state)
            if not actions:
                raise HTTPException(
                    status_code=409,
                    detail="No refund is waiting for approval in this chat.",
                )
            if len(body.decisions) != len(actions):
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Expected {len(actions)} decision(s) for this chat, "
                        f"got {len(body.decisions)}."
                    ),
                )
            decisions: list[dict[str, Any]] = []
            for decision in body.decisions:
                if decision.type == "approve":
                    decisions.append({"type": "approve"})
                else:
                    reason = (decision.message or "").strip() or _REJECT_REASON
                    decisions.append({"type": "reject", "message": reason})
            try:
                steps = stream_turn(agent, Command(resume={"decisions": decisions}),
                                    config)
                state = agent.get_state(config)
            except Exception as exc:  # R28: never crash the chat
                return apology_response(thread_id, exc)
            return turn_response(thread_id, state, steps)

    @app.get("/api/logs/summary")
    def logs_summary(
        _staff: dict[str, Any] = Depends(current_staff),
    ) -> dict[str, int]:
        """Return the eight log summary counts staff read (L7)."""
        return summarize_logs(log_path)

    @app.get("/api/logs/recent")
    def logs_recent(
        last: int = Query(default=20, ge=1, le=_MAX_LOG_LINES),
        _staff: dict[str, Any] = Depends(current_staff),
    ) -> dict[str, Any]:
        """Return the last `last` log lines in the readable CLI format (L8)."""
        path = Path(log_path)
        if not path.exists():
            return {"lines": []}
        # Keep memory and work proportional to the requested tail, even when
        # an operational log has grown large over a long running session.
        with path.open("r", encoding="utf-8") as handle:
            lines = deque(
                (line.strip() for line in handle if line.strip()), maxlen=last
            )
        return {"lines": [format_log_line(line) for line in lines]}

    @app.get("/api/staff/overview")
    def staff_overview(
        _staff: dict[str, Any] = Depends(current_staff),
    ) -> dict[str, Any]:
        """Return this run's tickets and refunds for the staff panel (R18)."""
        with lock:
            try:
                active_store = ensure_store()
            except RuntimeError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            return {
                "tickets": active_store.list_tickets(),
                "refunds": active_store.list_refunds(),
            }

    if static_dir is not None:
        resolved_static = Path(static_dir)
    elif _WEB_CHAT_OUT_DIR.is_dir():
        resolved_static = _WEB_CHAT_OUT_DIR
    else:
        resolved_static = _DEFAULT_STATIC_DIR
    if resolved_static.is_dir():
        app.mount(
            "/",
            StaticFiles(directory=resolved_static, html=True),
            name="frontend",
        )
    elif os.getenv("CUSTOMER_CHAT_URL", "").strip():
        customer_chat_url = os.environ["CUSTOMER_CHAT_URL"].strip()

        @app.get("/", include_in_schema=False)
        def customer_home() -> RedirectResponse:
            """Send visitors on the API hostname to the customer website."""
            return RedirectResponse(customer_chat_url)

    if _state_files is None and (blob := configured_blob_state()) is not None:
        def hosted_app(files: StateFiles) -> FastAPI:
            """Bind the normal routes to the SQLite files for one invocation."""
            return create_app(
                model=model, store=store, desk=desk, search=search, customers=customers,
                frontend_origin=frontend_origin, max_messages=max_messages, static_dir=static_dir,
                token_verifier=token_verifier, require_auth=require_auth, _state_files=files,
            )

        app.add_middleware(HostedRequests, blob=blob, factory=hosted_app)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_allowed_origins(frontend_origin),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    return app


# Factory entry point: `uvicorn copilot.api:create_app --factory --reload`.
# Kept for Phase 1 compatibility (`copilot.api:app`); nothing runs until a request.
app = create_app()


if __name__ == "__main__":  # pragma: no cover - helper for local runs
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
