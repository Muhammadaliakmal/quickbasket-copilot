"""Terminal commands for the QuickBasket support copilot (R27, R28, L8, K5, T11).

Usage:
    uv run python -m copilot.cli chat            # talk to the copilot
    uv run python -m copilot.cli triage "text"   # triage one message (R19-R23)
    uv run python -m copilot.cli logs            # eight-count summary (L7)
    uv run python -m copilot.cli logs --last 20  # last 20 events, readable
    uv run python -m copilot.cli rebuild-index   # rebuild the help index (K5)
    uv run python -m copilot.cli staff tickets   # open tickets, urgent first (T11)
    uv run python -m copilot.cli staff ticket T-0001
    uv run python -m copilot.cli staff reply T-0001 "Your rider is on the way"
    uv run python -m copilot.cli staff status T-0001 resolved
    uv run python -m copilot.cli staff approve T-0001
    uv run python -m copilot.cli staff reject T-0001 "reason"

The chat model is created once by `copilot.config.get_model()` (R29) and
passed into `build_agent`; nothing here hardcodes a model or a key.
"""
import json
import io
import os
import sys
import uuid
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Callable, Iterable

from langgraph.types import Command

from copilot.logs import log_event, summarize_logs
from copilot.safety import mask_pii

# L1/L8: one log file for everything; tests monkeypatch this to a temp path.
DEFAULT_LOG_PATH = Path("logs") / "copilot.jsonl"

# L8: friendly labels for the eight summary counts, in contract order.
_SUMMARY_LABELS = (
    ("messages_in", "messages in"),
    ("messages_out", "messages out"),
    ("tool_calls", "tool calls"),
    ("tool_errors", "tool errors"),
    ("blocked", "blocked"),
    ("refunds_approved", "refunds approved"),
    ("refunds_rejected", "refunds rejected"),
    ("errors", "errors"),
)

_GREETING = "QuickBasket support copilot. Type 'new' for a new chat, 'exit' to stop."
_APOLOGY = (
    "Copilot: Sorry, something went wrong on my side. Would you like me to "
    "create a ticket for a staff member to follow up?"
)
_EMPTY_REPLY = (
    "Copilot: Sorry, I could not put an answer together. Would you like me to "
    "create a ticket for a staff member to follow up?"
)
# G8: cap on approval rounds inside one customer message (guards a stuck loop).
_MAX_APPROVAL_ROUNDS = 20


def _text_of(message: Any) -> str:
    """Return plain text of a LangChain message, joining content blocks."""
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


def _last_reply(messages: Iterable[Any]) -> str | None:
    """Return the newest non-empty AI reply text in a message list, or None."""
    from langchain_core.messages import AIMessage

    for message in reversed(list(messages)):
        if isinstance(message, AIMessage):
            text = _text_of(message)
            if text.strip():
                return text
    return None


def _tool_steps_from_chunk(chunk: Any, shown_ids: set[str]) -> list[str]:
    """Read tool-call steps out of one `stream_mode="updates"` chunk (R27).

    Only AI messages that request tools produce a step; tool results and
    middleware hook chunks are ignored. Each call id is shown once.
    """
    from langchain_core.messages import AIMessage

    steps: list[str] = []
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
                name = call.get("name", "")
                # R27/L4: show the tool and its inputs, with personal data hidden.
                args_text = mask_pii(json.dumps(call.get("args", {}), ensure_ascii=False))
                steps.append(f"  [tool] {name} {args_text}")
    return steps


def _stream_turn(agent: Any, payload: Any, config: dict[str, Any],
                 shown_ids: set[str], print_fn: Callable[[str], Any]) -> None:
    """Stream one graph run (new message or resume) and print each new tool step (R27)."""
    for chunk in agent.stream(payload, config, stream_mode="updates"):
        for step in _tool_steps_from_chunk(chunk, shown_ids):
            print_fn(step)


def _pending_approval_actions(state: Any) -> list[dict[str, Any]]:
    """Refund approval requests waiting in the agent state (G8).

    Returns one dict per gated action across all pending interrupts; an empty
    list means the run finished without waiting for staff.
    """
    actions: list[dict[str, Any]] = []
    for pending in getattr(state, "interrupts", ()) or ():
        value = getattr(pending, "value", None)
        requests = value.get("action_requests") if isinstance(value, dict) else None
        if isinstance(requests, list):
            actions.extend(item for item in requests if isinstance(item, dict))
    return actions


def _ask_approval(action: dict[str, Any], read_line: Callable[[str], str],
                  print_fn: Callable[[str], Any]) -> dict[str, Any]:
    """Show one pending refund and read the staff approve/reject decision (G8).

    The tool name and inputs are shown with personal data masked. Unknown
    answers are asked again; if input ends or cannot be read, the refund is
    rejected, so money never moves without an explicit `approve`.
    """
    name = str(action.get("name", "issue_refund"))
    args_text = mask_pii(json.dumps(action.get("args", {}), ensure_ascii=False))
    print_fn(f"  [approval] {name} {args_text}")
    while True:
        try:
            answer = (read_line("Approve this refund? (approve/reject): ")
                      or "").strip().lower()
        except (EOFError, KeyboardInterrupt, StopIteration):
            print_fn("")
            return {"type": "reject", "message": "Rejected by staff"}
        if answer == "approve":
            return {"type": "approve"}
        if answer == "reject":
            try:
                reason = (read_line("Reason for rejection: ") or "").strip()
            except (EOFError, KeyboardInterrupt, StopIteration):
                print_fn("")
                reason = ""
            return {"type": "reject", "message": reason or "Rejected by staff"}
        print_fn("Please type approve or reject.")


def run_chat(agent: Any, log_path: str | Path = DEFAULT_LOG_PATH,
             input_fn: Callable[[str], str] | None = None,
             print_fn: Callable[[str], Any] = print,
             new_thread_id: Callable[[], str] | None = None) -> None:
    """Run the terminal chat loop (R26, R27, R28, G8).

    One chat = one thread id (`uuid4().hex`), so the agent's checkpointer keeps
    each chat's history apart. Typing `new` starts a fresh thread, `exit`
    (any capitals) ends the loop, and blank input is ignored without calling
    the model. While the assistant works, each tool step is printed as soon as
    the model requests it. When a refund pauses for approval (G8), the staff
    member sees the masked refund details and answers approve/reject (plus a
    reason on reject); the run resumes until no approval is pending. The reply
    is printed only after the whole run and all checks have ended.

    Args:
        agent: compiled agent from `build_agent` (or a test double with
            `stream` and `get_state`).
        log_path: JSON Lines log file for chat-level error lines (L3).
        input_fn: reads one line of staff input; defaults to `input`.
        print_fn: receives each output line; defaults to `print`.
        new_thread_id: makes a new chat id; defaults to `uuid.uuid4().hex`.
    """
    read_line = input_fn if input_fn is not None else input
    make_id = new_thread_id if new_thread_id is not None else (lambda: uuid.uuid4().hex)

    thread_id = make_id()
    print_fn(_GREETING)
    while True:
        try:
            raw = read_line("You: ")
        except (EOFError, KeyboardInterrupt):
            print_fn("")
            break

        text = (raw or "").strip()
        if not text:
            continue  # blank input is ignored, never sent to the model
        command = text.lower()
        if command == "exit":
            break
        if command == "new":
            thread_id = make_id()
            print_fn("New chat started.")
            continue

        config = {"configurable": {"thread_id": thread_id}}
        try:
            shown_ids: set[str] = set()
            _stream_turn(
                agent,
                {"messages": [{"role": "user", "content": text}]},
                config,
                shown_ids,
                print_fn,
            )
            state = agent.get_state(config)
            rounds = 0
            while actions := _pending_approval_actions(state):
                rounds += 1
                if rounds > _MAX_APPROVAL_ROUNDS:
                    raise RuntimeError("too many approval rounds in one message")
                decisions = [
                    _ask_approval(action, read_line, print_fn) for action in actions
                ]
                # G8: batched mode resumes with one decision per pending action.
                _stream_turn(agent, Command(resume={"decisions": decisions}),
                             config, shown_ids, print_fn)
                state = agent.get_state(config)
            messages = (getattr(state, "values", None) or {}).get("messages", [])
            reply = _last_reply(messages)
        except Exception as exc:  # R28: never crash the chat
            log_event(log_path, "error", thread_id=thread_id, where="chat",
                      error=f"{type(exc).__name__}: {exc}")
            print_fn(_APOLOGY)
            continue

        # R27: the reply appears only now, after the whole run has ended.
        print_fn(f"Copilot: {reply}" if reply else _EMPTY_REPLY)

    print_fn("Goodbye.")


def format_log_line(line: str | dict[str, Any]) -> str:
    """Turn one log line into an easy-to-read single line for staff (L8).

    Layout: `time LEVEL event thread=<first 8 chars> key=value ...` — thread id
    is shortened for reading, strings are quoted, other values kept as JSON.
    A broken JSON line is shown as unreadable rather than crashing.
    """
    if isinstance(line, str):
        raw = line.strip()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return f"(unreadable log line) {raw}"
    else:
        data = line
        raw = ""
    if not isinstance(data, dict):
        return f"(unreadable log line) {raw}"

    parts = [
        str(data.get("time", "")),
        str(data.get("level", "")).ljust(7),
        str(data.get("event", "")),
    ]
    thread_id = data.get("thread_id")
    if thread_id is not None:
        parts.append(f"thread={str(thread_id)[:8]}")
    for key, value in data.items():
        if key in ("time", "level", "event", "thread_id"):
            continue
        if isinstance(value, str):
            parts.append(f'{key}="{value}"')
        else:
            parts.append(f"{key}={json.dumps(value, ensure_ascii=False)}")
    return " ".join(parts)


def show_logs(path: str | Path = DEFAULT_LOG_PATH, last: int | None = None,
              print_fn: Callable[[str], Any] = print) -> None:
    """Print the log summary, or the last N log lines readably (L7, L8).

    Args:
        path: JSON Lines log file.
        last: `None` prints the eight summary counts; a positive number prints
            that many most recent lines, one event per line.
        print_fn: receives each output line; defaults to `print`.
    """
    log_path = Path(path)
    if last is None:
        summary = summarize_logs(log_path)
        print_fn(f"Log summary ({log_path}):")
        for key, label in _SUMMARY_LABELS:
            print_fn(f"  {label}: {summary[key]}")
        return

    lines: list[str] = []
    if log_path.exists():
        lines = [line for line in log_path.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
    if not lines:
        print_fn("No log entries yet.")
        return
    for line in lines[-last:]:
        print_fn(format_log_line(line))


def _run_chat_command() -> int:
    """Start the real chat: settings -> model -> store -> agent -> loop."""
    from copilot.agent import build_agent
    from copilot.config import get_model
    from copilot.store import Store

    try:
        model = get_model()
    except RuntimeError as exc:
        print(f"Configuration error: {exc}")
        return 1
    agent = build_agent(model, Store(), log_path=DEFAULT_LOG_PATH)
    run_chat(agent, log_path=DEFAULT_LOG_PATH)
    return 0


def _run_triage_command(message: str) -> int:
    """Triage one customer message and print the structured result (R19-R23).

    Creates the model through `copilot.config.get_model()` (R29); missing
    settings print a clear configuration error and return 1. A model failure
    also returns 1 with a short message instead of a traceback.
    """
    from copilot.config import get_model
    from copilot.triage import triage_message

    try:
        model = get_model()
    except RuntimeError as exc:
        print(f"Configuration error: {exc}")
        return 1
    try:
        result = triage_message(message, model)
    except Exception as exc:  # a failed triage command must stay readable
        print(f"Triage failed: {type(exc).__name__}: {exc}")
        return 1
    print(f"Category: {result.category}")
    print(f"Priority: {result.priority}")
    print(f"Language: {result.language}")
    print(f"Order ID: {result.order_id or 'none'}")
    print(f"Summary: {result.summary}")
    print(f"Needs human: {'yes' if result.needs_human else 'no'}")
    return 0


def _run_rebuild_index_command() -> int:
    """K5: rebuild the Pinecone help index from the settings and print the counts.

    Embeddings and the Pinecone client come from `copilot.config` (G18). A
    missing setting or unreachable Pinecone prints a clear message and returns
    1 instead of a traceback.
    """
    from copilot.config import get_embeddings, get_help_namespace, get_vector_client
    from copilot.knowledge import build_index

    try:
        embeddings = get_embeddings()
        client = get_vector_client()
    except Exception as exc:
        print(f"Configuration error: {exc}")
        return 1

    collection = get_help_namespace()
    try:
        result = build_index(client, embeddings, collection=collection)
    except Exception as exc:
        print(f"Could not rebuild the help index: {type(exc).__name__}: {exc}")
        return 1
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()
    print(f"Help index rebuilt: {result['pages']} pages, {result['chunks']} chunks.")
    return 0


_STAFF_USAGE = (
    "Usage: python -m copilot.cli staff "
    '{tickets | ticket T-0001 | reply T-0001 "text" | status T-0001 resolved | '
    'approve T-0001 | reject T-0001 "reason"}'
)


def _print_ticket(ticket: dict[str, Any]) -> None:
    """Print every T2 field of one ticket for staff (T2, T11)."""
    for key in (
        "ticket_id",
        "customer_id",
        "order_id",
        "category",
        "priority",
        "status",
        "reason",
        "summary",
        "chat_summary",
        "created_at",
        "updated_at",
        "staff_reply",
        "internal_note",
        "sku",
        "amount",
        "refund_reason",
    ):
        if key not in ticket:
            continue
        value = ticket[key]
        print(f"{key}: {'' if value is None else value}")


def _run_staff_command(
    args: list[str], *, db_path: str | Path | None = None, log_path: str | Path = DEFAULT_LOG_PATH,
) -> int:
    """Run one staff desk command against the SQLite ticket file (T11, T13).

    The desk and store both open the DB_PATH file, so staff see the same
    tickets and refunds as the customer backend. Status changes follow the T3
    table, replies move a ticket to `waiting_on_customer`, and approving a
    refund ticket re-checks every refund rule before paying (R14).
    """
    from copilot.tickets import (
        TicketDesk,
        approve_refund_ticket,
        db_path_from_settings,
        reject_refund_ticket,
    )

    if not args:
        print(_STAFF_USAGE)
        return 1
    sub = args[0]
    db_path = db_path or db_path_from_settings()
    desk = TicketDesk(db_path=db_path)
    try:
        if sub == "tickets" and len(args) == 1:
            tickets = desk.open_tickets()
            if not tickets:
                print("No open tickets.")
                return 0
            for ticket in tickets:
                print(
                    f"{ticket['ticket_id']} | {ticket['priority']} | "
                    f"{ticket['status']} | {ticket['customer_id']} | "
                    f"order {ticket['order_id'] or '-'} | {ticket['summary']}"
                )
            return 0

        if sub == "ticket" and len(args) == 2:
            ticket = desk.get(args[1])
            if ticket is None:
                print("Ticket not found.")
                return 1
            _print_ticket(ticket)
            return 0

        if sub == "reply" and len(args) >= 3:
            ticket_id = args[1].strip().upper()
            text = " ".join(args[2:]).strip()
            result = desk.reply(ticket_id, text)
            if not result.get("ok"):
                print(f"Could not reply: {result.get('error', 'unknown error')}")
                return 1
            log_event(
                log_path,
                "ticket_updated",
                ticket_id=ticket_id,
                status="waiting_on_customer",
            )
            print(f"Reply saved. Ticket {ticket_id} is waiting_on_customer.")
            return 0

        if sub == "status" and len(args) == 3:
            ticket_id = args[1].strip().upper()
            status = args[2].strip().lower()
            result = desk.set_status(ticket_id, status)
            if not result.get("ok"):
                print(f"Could not change status: {result.get('error', 'unknown error')}")
                return 1
            log_event(
                log_path,
                "ticket_updated",
                ticket_id=ticket_id,
                status=status,
            )
            print(f"Ticket {ticket_id} status changed to {status}.")
            return 0

        if sub == "approve" and len(args) == 2:
            from copilot.store import Store

            ticket_id = args[1].strip().upper()
            store = Store(db_path=db_path)
            try:
                result = approve_refund_ticket(desk, store, ticket_id)
            finally:
                store.close()
            if not result.get("ok"):
                print(f"Refund not approved: {result.get('error', 'unknown error')}")
                return 1
            log_event(
                log_path,
                "ticket_updated",
                ticket_id=ticket_id,
                status="resolved",
            )
            log_event(
                log_path,
                "refund_paid",
                refund_id=result["refund_id"],
                amount=result["amount"],
            )
            print(
                f"Refund {result['refund_id']} paid: Rs {result['amount']}. "
                f"Ticket {ticket_id} is resolved."
            )
            return 0

        if sub == "reject" and len(args) >= 3:
            ticket_id = args[1].strip().upper()
            reason = " ".join(args[2:]).strip()
            result = reject_refund_ticket(desk, ticket_id, reason)
            if not result.get("ok"):
                print(f"Refund not rejected: {result.get('error', 'unknown error')}")
                return 1
            log_event(
                log_path,
                "ticket_updated",
                ticket_id=ticket_id,
                status="resolved",
            )
            print(f"Ticket {ticket_id} rejected and resolved.")
            return 0

        print(_STAFF_USAGE)
        return 1
    finally:
        desk.close()


def _parse_last(rest: list[str]) -> tuple[int | None, int]:
    """Parse the options after `logs` (only `--last N`, N a positive integer).

    Returns `(last, exit_code)`; exit_code is 0 on success and 1 with a clear
    message printed when the option is unknown or N is not positive.
    """
    if not rest:
        return None, 0
    if len(rest) == 2 and rest[0] == "--last":
        raw = rest[1].strip()
        try:
            value = int(raw)
        except ValueError:
            value = 0
        if value > 0:
            return value, 0
        print(f"--last needs a positive whole number (got {rest[1]!r}), e.g. logs --last 20.")
        return None, 1
    print("Usage: python -m copilot.cli logs [--last N]  (N is a positive whole number).")
    return None, 1


def _run_configured_staff_command(args: list[str]) -> int:
    """Point terminal staff commands at the same hosted workspace as the API."""
    from copilot.hosted_state import StateUnavailable, commit, configured_blob_state, unpack

    try:
        blob = configured_blob_state()
        if blob is None:
            return _run_staff_command(args, log_path=DEFAULT_LOG_PATH)
        with blob.client:
            snapshot = blob.load()
            with unpack(snapshot) as files:
                output = io.StringIO()
                with redirect_stdout(output):
                    code = _run_staff_command(args, db_path=files.database, log_path=files.log)
                if code == 0 and args[0] in {"reply", "status", "approve", "reject"}:
                    commit(blob, snapshot, files)
                print(output.getvalue(), end="")
                return code
    except StateUnavailable as exc:
        print(str(exc))
        return 1


def main(argv: list[str] | None = None) -> int:
    """Run a CLI command and return the exit code: 0 ok, 1 problem (R27, L8)."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help", "help"):
        print(
            "Usage: python -m copilot.cli "
            '{chat | triage "message" | logs [--last N] | rebuild-index | '
            'staff tickets|ticket|reply|status|approve|reject}'
        )
        return 0 if args else 1

    command = args[0]
    if command == "chat":
        if len(args) > 1:
            print("The chat command takes no options.")
            return 1
        return _run_chat_command()
    if command == "triage":
        message = " ".join(args[1:]).strip()
        if not message:
            print('Usage: python -m copilot.cli triage "message"')
            return 1
        return _run_triage_command(message)
    if command == "logs":
        last, code = _parse_last(args[1:])
        if code != 0:
            return code
        show_logs(DEFAULT_LOG_PATH, last=last)
        return 0
    if command == "rebuild-index":
        if len(args) > 1:
            print("The rebuild-index command takes no options.")
            return 1
        return _run_rebuild_index_command()
    if command == "staff":
        return _run_configured_staff_command(args[1:])

    print(
        f"Unknown command {command!r}. "
        'Use: chat, triage "message", logs [--last N], rebuild-index, staff.'
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
