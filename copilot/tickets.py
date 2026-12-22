"""Customer ticket desk, handover detection and refund tickets (Feature 6: T1-T13).

Tickets live in SQLite so they survive a restart (T1, X3). Status changes are
checked against the T3 table in plain Python, never by the model (T13). The
staff terminal and the customer API share this module. No model is created
here; triage is done by the caller before `TicketDesk.create` (T6, X4).
"""
import os
import re
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from copilot.safety import mask_pii
from copilot.store import normalize_order_id
from copilot.triage import _LEGAL_WORDS, _SAFETY_WORDS, _mentions_any

# T4: every handover reason and its default priority.
REASONS: dict[str, str] = {
    "not_found": "normal",
    "asked_for_human": "normal",
    "refund_review": "high",
    "safety": "urgent",
    "legal": "high",
    "chat_flagged": "high",
    "tool_error": "normal",
}

# T3: the five statuses and the only allowed changes between them.
STATUSES: tuple[str, ...] = (
    "open",
    "in_progress",
    "waiting_on_customer",
    "resolved",
    "closed",
)
MOVES: dict[str, tuple[str, ...]] = {
    "open": ("in_progress", "waiting_on_customer", "resolved"),
    "in_progress": ("waiting_on_customer", "resolved"),
    "waiting_on_customer": ("in_progress", "resolved"),
    "resolved": ("closed", "in_progress"),
    "closed": (),
}
_ACTIVE_STATUSES = ("open", "in_progress", "waiting_on_customer")

# R16: the same closed lists the Phase 1 store uses.
_CATEGORIES = frozenset(
    {"order_status", "refund", "delivery_problem",
     "product_question", "complaint", "other"}
)
_PRIORITIES = frozenset({"low", "normal", "high", "urgent"})
_PRIORITY_RANK = {"low": 0, "normal": 1, "high": 2, "urgent": 3}

# T2: summary and chat-summary limits.
_SUMMARY_LIMIT = 200
_CHAT_SUMMARY_LIMIT = 500

# T5: the exact customer phrases that ask for a person, with any capitals and
# any extra spaces between the words.
_HUMAN_PHRASES = (
    "human",
    "real person",
    "talk to someone",
    "talk to a person",
    "customer care",
    "manager",
    "agent se baat",
    "insaan se baat",
    "kisi se baat",
    "banday se baat",
)
_HUMAN_PATTERNS = tuple(
    re.compile(
        r"\b" + r"\s+".join(re.escape(part) for part in phrase.split()) + r"\b",
        re.IGNORECASE,
    )
    for phrase in _HUMAN_PHRASES
)


def detect_handover(text: str) -> str | None:
    """Decide whether one customer message must go to a person (T4, T5, R21, R22).

    Checks in the contract order: a safety word first (`safety`), then a legal
    or public-complaint word (`legal`), then a request for a person
    (`asked_for_human`). Safety and legal words are whole words, so "shocked"
    is not "shock" (R21).
    """
    if not isinstance(text, str) or not text.strip():
        return None
    if _mentions_any(text, _SAFETY_WORDS):
        return "safety"
    if _mentions_any(text, _LEGAL_WORDS):
        return "legal"
    if any(pattern.search(text) for pattern in _HUMAN_PATTERNS):
        return "asked_for_human"
    return None


def db_path_from_settings() -> str:
    """Return the SQLite file path from the DB_PATH setting (T1, X3).

    Missing or blank falls back to `db/quickbasket.db`, the default from the
    settings table in TECH-REQUIREMENTS-PHASE-2 section 3.
    """
    return os.getenv("DB_PATH", "").strip() or "db/quickbasket.db"


def _now() -> str:
    """Return the current local time as a compact ISO string for ticket fields."""
    return datetime.now().isoformat(timespec="seconds")


def _clean_text(text: Any, limit: int | None = None) -> str:
    """Mask personal data, flatten whitespace and optionally cut to `limit`."""
    cleaned = " ".join(mask_pii(str(text or "")).split())
    return cleaned if limit is None else cleaned[:limit]


class TicketDesk:
    """SQLite-backed customer ticket desk (T1-T3, T7, T10, T11).

    One connection per desk is kept open; `:memory:` is used by tests and a
    file path by the app and staff CLI. Every write is committed immediately,
    so a new `TicketDesk` on the same file sees all earlier tickets.
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        """Open the ticket database and create the table when missing (T1)."""
        self._path = str(db_path)
        if self._path != ":memory:":
            Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self._path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS tickets (
                ticket_id TEXT PRIMARY KEY,
                customer_id TEXT NOT NULL,
                order_id TEXT,
                category TEXT NOT NULL,
                priority TEXT NOT NULL,
                status TEXT NOT NULL,
                reason TEXT NOT NULL,
                summary TEXT NOT NULL,
                chat_summary TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                staff_reply TEXT NOT NULL DEFAULT '',
                internal_note TEXT NOT NULL DEFAULT '',
                sku TEXT,
                amount INTEGER,
                refund_reason TEXT
            );
            """
        )
        self._db.commit()

    def close(self) -> None:
        """Close the SQLite connection."""
        with self._lock:
            self._db.close()

    @staticmethod
    def _normalise_id(ticket_id: Any) -> str:
        """Return a ticket number in the canonical `T-0001` form."""
        return str(ticket_id or "").strip().upper()

    @staticmethod
    def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
        """Turn one database row into a fresh ticket dict (T2)."""
        return dict(row) if row is not None else None

    def _next_ticket_id(self) -> str:
        """Return the next free `T-0001` style number (T1/T2)."""
        rows = self._db.execute("SELECT ticket_id FROM tickets").fetchall()
        highest = 0
        for row in rows:
            value = str(row["ticket_id"])
            try:
                highest = max(highest, int(value.split("-", 1)[1]))
            except (IndexError, ValueError):
                continue
        return f"T-{highest + 1:04d}"

    def create(
        self,
        customer_id: str,
        reason: str,
        summary: str,
        category: str = "other",
        priority: str | None = None,
        order_id: str | None = None,
        chat_summary: str = "",
        refund: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create or find one ticket and return its number and status (T2, T7).

        `priority` is raised to the higher of `REASONS[reason]` and the given
        priority. A second active ticket for the same customer and order (or
        the same reason when there is no order) gets a note and returns the
        existing number with `existing: True` (T7).
        """
        with self._lock, self._db:
            customer = str(customer_id or "").strip()
            if not customer:
                return {"ok": False, "error": "customer id is required"}
            if not isinstance(reason, str) or reason not in REASONS:
                return {"ok": False, "error": "unknown ticket reason"}
            if not isinstance(summary, str) or not summary.strip():
                return {"ok": False, "error": "summary must be 1 to 200 characters"}
            clean_summary = summary.strip()
            if len(clean_summary) > _SUMMARY_LIMIT:
                return {"ok": False, "error": "summary must be 1 to 200 characters"}
            if category not in _CATEGORIES:
                return {"ok": False, "error": "unknown ticket category"}
            if priority is not None and priority not in _PRIORITIES:
                return {"ok": False, "error": "unknown ticket priority"}

            chosen_priority = REASONS[reason]
            if priority is not None and (
                _PRIORITY_RANK[priority] > _PRIORITY_RANK[chosen_priority]
            ):
                chosen_priority = priority

            clean_order: str | None = None
            if order_id is not None and str(order_id).strip():
                clean_order = normalize_order_id(str(order_id))
                if clean_order is None:
                    return {"ok": False, "error": "invalid order ID"}

            refund_sku: str | None = None
            refund_amount: int | None = None
            refund_reason: str | None = None
            if refund is not None:
                if not isinstance(refund, dict):
                    return {"ok": False, "error": "refund must be a dict"}
                refund_sku = str(refund.get("sku", "")).strip() or None
                raw_amount = refund.get("amount")
                try:
                    refund_amount = int(raw_amount) if raw_amount is not None else None
                except (TypeError, ValueError):
                    return {"ok": False, "error": "refund amount must be a number"}
                refund_reason = str(refund.get("refund_reason", "")).strip() or None

            # T7: the lookup and write must share a transaction across desk instances.
            self._db.execute("BEGIN IMMEDIATE")
            existing = self._find_existing(customer, reason, clean_order)
            if existing is not None:
                note = f"Customer contacted again ({reason}): {_clean_text(clean_summary)}"
                new_priority = max(
                    existing["priority"], chosen_priority, key=_PRIORITY_RANK.__getitem__
                )
                if reason == "refund_review" and refund_sku and refund_amount is not None:
                    details = f"Refund review for {refund_sku}, Rs {refund_amount}, {refund_reason}."
                    note += f" {_clean_text(details)}"
                    # T8: attach the first refund to the existing order ticket for staff approval.
                    # Keep later requests as notes so they cannot replace the item being reviewed.
                    if existing["sku"] is None or existing["amount"] is None:
                        self._db.execute(
                            "UPDATE tickets SET reason = ?, sku = ?, amount = ?, refund_reason = ? "
                            "WHERE ticket_id = ?",
                            (
                                reason, refund_sku, refund_amount, refund_reason,
                                existing["ticket_id"],
                            ),
                        )
                        note += f" Previous ticket reason: {existing['reason']}."
                previous_note = existing["internal_note"]
                self._db.execute(
                    "UPDATE tickets SET internal_note = ?, priority = ?, updated_at = ? "
                    "WHERE ticket_id = ?",
                    (
                        f"{previous_note}\n{note}" if previous_note else note,
                        new_priority,
                        _now(),
                        existing["ticket_id"],
                    ),
                )
                return {
                    "ok": True,
                    "ticket_id": existing["ticket_id"],
                    "status": existing["status"],
                    "existing": True,
                }

            now = _now()
            ticket_id = self._next_ticket_id()
            self._db.execute(
                """
                INSERT INTO tickets (
                    ticket_id, customer_id, order_id, category, priority, status,
                    reason, summary, chat_summary, created_at, updated_at,
                    staff_reply, internal_note, sku, amount, refund_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticket_id,
                    customer,
                    clean_order,
                    category,
                    chosen_priority,
                    "open",
                    reason,
                    _clean_text(clean_summary),
                    _clean_text(chat_summary, _CHAT_SUMMARY_LIMIT),
                    now,
                    now,
                    "",
                    "",
                    refund_sku,
                    refund_amount,
                    refund_reason,
                ),
            )
            return {
                "ok": True,
                "ticket_id": ticket_id,
                "status": "open",
                "existing": False,
            }

    def _find_existing(
        self, customer_id: str, reason: str, order_id: str | None
    ) -> dict[str, Any] | None:
        """Find the active ticket T7 says a new handover belongs to."""
        placeholders = ", ".join("?" for _ in _ACTIVE_STATUSES)
        if order_id is not None:
            row = self._db.execute(
                f"SELECT * FROM tickets WHERE customer_id = ? AND order_id = ? "
                f"AND status IN ({placeholders}) ORDER BY ticket_id LIMIT 1",
                (customer_id, order_id, *_ACTIVE_STATUSES),
            ).fetchone()
        else:
            row = self._db.execute(
                f"SELECT * FROM tickets WHERE customer_id = ? AND order_id IS NULL "
                f"AND reason = ? AND status IN ({placeholders}) "
                "ORDER BY ticket_id LIMIT 1",
                (customer_id, reason, *_ACTIVE_STATUSES),
            ).fetchone()
        return self._row_to_dict(row)

    def get(self, ticket_id: str) -> dict[str, Any] | None:
        """Return every T2 field for one ticket, or `None` when it does not exist."""
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM tickets WHERE ticket_id = ?",
                (self._normalise_id(ticket_id),),
            ).fetchone()
            return self._row_to_dict(row)

    def for_customer(self, customer_id: str) -> list[dict[str, Any]]:
        """Return only the five fields a customer may see (T10)."""
        with self._lock:
            rows = self._db.execute(
                "SELECT ticket_id, status, summary, order_id, staff_reply "
                "FROM tickets WHERE customer_id = ? ORDER BY ticket_id",
                (str(customer_id or "").strip(),),
            ).fetchall()
            return [dict(row) for row in rows]

    def open_tickets(self) -> list[dict[str, Any]]:
        """Return active tickets, urgent first, then oldest first (T11)."""
        with self._lock:
            placeholders = ", ".join("?" for _ in _ACTIVE_STATUSES)
            rows = self._db.execute(
                f"SELECT * FROM tickets WHERE status IN ({placeholders})",
                _ACTIVE_STATUSES,
            ).fetchall()
            tickets = [dict(row) for row in rows]
        tickets.sort(key=lambda ticket: (
            0 if ticket["priority"] == "urgent" else 1,
            ticket["created_at"],
            ticket["ticket_id"],
        ))
        return tickets

    def set_status(self, ticket_id: str, status: str) -> dict[str, Any]:
        """Change one ticket's status only when the T3 table allows it."""
        with self._lock:
            ticket = self.get(ticket_id)
            if ticket is None:
                return {"ok": False, "error": "ticket not found"}
            if status not in STATUSES:
                return {"ok": False, "error": "unknown ticket status"}
            if status not in MOVES[ticket["status"]]:
                return {
                    "ok": False,
                    "error": (
                        f"cannot change status from {ticket['status']} to {status}"
                    ),
                }
            self._db.execute(
                "UPDATE tickets SET status = ?, updated_at = ? WHERE ticket_id = ?",
                (status, _now(), ticket["ticket_id"]),
            )
            self._db.commit()
            return {"ok": True}

    def reply(self, ticket_id: str, text: str) -> dict[str, Any]:
        """Save a staff reply and put the ticket in `waiting_on_customer` (T11)."""
        with self._lock:
            ticket = self.get(ticket_id)
            if ticket is None:
                return {"ok": False, "error": "ticket not found"}
            if ticket["status"] == "closed":
                return {"ok": False, "error": "closed ticket cannot be updated"}
            clean = _clean_text(text)
            if not clean:
                return {"ok": False, "error": "reply cannot be empty"}
            self._db.execute(
                "UPDATE tickets SET staff_reply = ?, status = ?, updated_at = ? "
                "WHERE ticket_id = ?",
                (clean, "waiting_on_customer", _now(), ticket["ticket_id"]),
            )
            self._db.commit()
            return {"ok": True}

    def add_note(self, ticket_id: str, text: str) -> dict[str, Any]:
        """Append one masked line to a ticket's internal note (T7)."""
        with self._lock:
            ticket = self.get(ticket_id)
            if ticket is None:
                return {"ok": False, "error": "ticket not found"}
            clean = _clean_text(text)
            if not clean:
                return {"ok": False, "error": "note cannot be empty"}
            existing = ticket.get("internal_note") or ""
            note = f"{existing}\n{clean}" if existing else clean
            self._db.execute(
                "UPDATE tickets SET internal_note = ?, updated_at = ? "
                "WHERE ticket_id = ?",
                (note, _now(), ticket["ticket_id"]),
            )
            self._db.commit()
            return {"ok": True}


def approve_refund_ticket(desk: TicketDesk, store: Any, ticket_id: str) -> dict[str, Any]:
    """Approve one refund ticket, re-checking every refund rule before paying (T11).

    Returns `{"ok": True, "refund_id", "amount"}` and resolves the ticket, or
    `{"ok": False, "error"}` and pays nothing when the item is no longer
    eligible.
    """
    ticket = desk.get(ticket_id)
    if ticket is None:
        return {"ok": False, "error": "ticket not found"}
    if ticket["reason"] != "refund_review" or not ticket.get("sku") \
            or ticket.get("amount") is None:
        return {"ok": False, "error": "not a refund ticket"}
    if ticket["status"] in ("resolved", "closed"):
        return {"ok": False, "error": "refund ticket is already handled"}

    result = store.issue_refund(
        ticket["order_id"], ticket["sku"], ticket.get("refund_reason") or ""
    )
    if not result.get("ok"):
        return {"ok": False, "error": result.get("error", "refund was refused")}
    status = desk.set_status(ticket["ticket_id"], "resolved")
    if not status.get("ok"):
        return {"ok": False, "error": status.get("error", "could not resolve ticket")}
    return {
        "ok": True,
        "refund_id": result["refund_id"],
        "amount": result["amount"],
    }


def reject_refund_ticket(
    desk: TicketDesk, ticket_id: str, reason: str
) -> dict[str, Any]:
    """Reject one refund ticket with a staff reply and resolve it (T11)."""
    ticket = desk.get(ticket_id)
    if ticket is None:
        return {"ok": False, "error": "ticket not found"}
    if ticket["reason"] != "refund_review":
        return {"ok": False, "error": "not a refund ticket"}
    if ticket["status"] in ("resolved", "closed"):
        return {"ok": False, "error": "refund ticket is already handled"}
    clean_reason = _clean_text(reason) or "Refund request rejected by staff"
    with desk._lock:
        desk._db.execute(
            "UPDATE tickets SET staff_reply = ?, status = ?, updated_at = ? "
            "WHERE ticket_id = ?",
            (clean_reason, "resolved", _now(), ticket["ticket_id"]),
        )
        desk._db.commit()
    return {"ok": True}
