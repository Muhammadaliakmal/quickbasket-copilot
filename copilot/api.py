"""FastAPI backend for the QuickBasket support copilot (bonus: backend).

Exposes the existing agent, store and logs over a small JSON API so the React
frontend (or any other client) can chat with the copilot, approve or reject
refunds and read the staff logs. Guardrails, masking and money rules stay in
`agent.py`, `safety.py`, `store.py` and `logs.py`; this module only connects
HTTP to them. The chat model is created through `copilot.config.get_model()`
on the first chat request (or injected for tests), never at import time, so
tests, health checks and the staff overview never need a key or the network.

Run it with:
    uv run uvicorn copilot.api:app --reload --port 8000
"""
import os
import tempfile
import threading
import uuid
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage
from langgraph.types import Command
from pydantic import BaseModel, Field

from copilot.auth import AuthError, build_clerk_verifier
from copilot.cli import DEFAULT_LOG_PATH, format_log_line
from copilot.logs import log_event, summarize_logs
from copilot.safety import mask_pii

# R28: the same friendly apology the CLI shows when a run breaks.
_APOLOGY = (
    "Copilot: Sorry, something went wrong on my side. Would you like me to "
    "create a ticket for a staff member to follow up?"
)
# G8: default rejection reason when staff leave the reason blank.
_REJECT_REASON = "Rejected by staff"
# API hygiene: message size cap (the G1 guardrail still handles > 1,000) and
# how many recent log lines a client may ask for.
_MAX_MESSAGE_CHARS = 20000
_MAX_LOG_LINES = 200
# Bonus: built frontend folder served at / for a single-service deployment.
_DEFAULT_STATIC_DIR = Path(__file__).resolve().parent.parent / "frontend" / "dist"
_DEFAULT_FRONTEND_ORIGINS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)


class ChatRequest(BaseModel):
    """One customer message; omit `thread_id` to start a new chat."""

    message: str = Field(max_length=_MAX_MESSAGE_CHARS)
    thread_id: str | None = Field(default=None, max_length=64)


class Decision(BaseModel):
    """One staff decision on a pending refund (approve, or reject with a reason)."""

    type: Literal["approve", "reject"]
    message: str | None = Field(default=None, max_length=500)


class ApprovalRequest(BaseModel):
    """Staff decisions for every refund waiting in one chat (batched mode, G8)."""

    decisions: list[Decision]


def _allowed_origins() -> list[str]:
    """CORS origins for the dev frontend; `FRONTEND_ORIGINS` overrides them."""
    raw = os.getenv("FRONTEND_ORIGINS", "")
    origins = [item.strip().rstrip("/") for item in raw.split(",")]
    return [origin for origin in origins if origin] or list(_DEFAULT_FRONTEND_ORIGINS)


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
    log_path: str | Path | None = None,
    static_dir: str | Path | None = None,
    token_verifier: Callable[[str], dict[str, Any]] | None = None,
    require_auth: bool | None = None,
) -> FastAPI:
    """Build the FastAPI app around one copilot agent, store and log file.

    Args:
        model: chat model to use; `None` creates the real one with
            `copilot.config.get_model()` on the first chat request (never at
            import time and never for tests that pass the fake model, R29).
        store: `Store` shared by the chats; `None` builds one on first use.
        log_path: JSON Lines log file written by the agent and API errors;
            defaults to instance-local scratch storage on Vercel.
        static_dir: built frontend folder to serve at `/`; `None` uses
            `frontend/dist` when it exists.
        token_verifier: optional bearer-token verifier injected by tests; when
            omitted, `CLERK_ISSUER` turns on Clerk verification for the API.
        require_auth: explicitly turn bearer auth on or off; `None` enables it
            when `CLERK_ISSUER` is set or a `token_verifier` is passed.
    """
    if log_path is None:
        log_path = DEFAULT_LOG_PATH
        if os.getenv("VERCEL") == "1":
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

    app = FastAPI(title="QuickBasket Support Copilot API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_allowed_origins(),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    runtime: dict[str, Any] = {"agent": None, "store": store, "model": model}
    lock = threading.Lock()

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
        """Return the shared store, building the default one on first use."""
        if runtime["store"] is None:
            from copilot.store import Store

            runtime["store"] = Store()
        return runtime["store"]

    def ensure_agent() -> Any:
        """Return the agent, creating the model and graph on first chat use."""
        if runtime["agent"] is None:
            active_store = ensure_store()
            if runtime["model"] is None:
                from copilot.config import get_model

                runtime["model"] = get_model()
            from copilot.agent import build_agent

            runtime["agent"] = build_agent(
                runtime["model"], active_store, log_path=log_path
            )
        return runtime["agent"]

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

    @app.post("/api/chat")
    def chat(
        body: ChatRequest,
        _staff: dict[str, Any] = Depends(current_staff),
    ) -> dict[str, Any]:
        """Run one customer message and return the reply, tool steps and any pending approval."""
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

    resolved_static = (
        Path(static_dir) if static_dir is not None else _DEFAULT_STATIC_DIR
    )
    if resolved_static.is_dir():
        app.mount(
            "/",
            StaticFiles(directory=resolved_static, html=True),
            name="frontend",
        )
    return app


# `uvicorn copilot.api:app` entry point; nothing is created until a request.
app = create_app()


if __name__ == "__main__":  # pragma: no cover - helper for local runs
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
