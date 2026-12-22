"""Store tools: orders, products, refunds and tickets (CLIENT-BRIEF Feature 1, R1-R18).

Plain Python, no AI. Every business rule lives here in code, never only in a
prompt (R14, G10): the model's instructions are never trusted with money.
Each store instance keeps its own tickets and refunds — no globals (R18).
"""
import json
import re
import sqlite3
import threading
from datetime import date
from pathlib import Path

from copilot.config import store_today
from copilot.safety import mask_pii

# R1: an order ID is "QB-" + exactly 4 digits. The customer's text is cleaned
# first (case, spaces, "#" prefixes), then matched against this shape, so
# "QB-100" (3 digits) and "QB-10011" (5 digits) stay rejected.
_ORDER_ID_RE = re.compile(r"^qb-?(\d{4})$")

# R9: the six refund reasons a customer may give.
_REFUND_REASONS = frozenset(
    {"damaged", "wrong_item", "missing", "expired", "not_working", "changed_mind"}
)

# R10: which reasons fit which product category (CLIENT-BRIEF table).
_REASON_CATEGORIES: dict[str, frozenset[str]] = {
    "damaged": frozenset({"fresh", "grocery", "household", "electronics"}),
    "wrong_item": frozenset({"fresh", "grocery", "household", "electronics"}),
    "missing": frozenset({"fresh", "grocery", "household", "electronics"}),
    "expired": frozenset({"fresh", "grocery"}),
    "not_working": frozenset({"electronics"}),
    "changed_mind": frozenset({"grocery", "household"}),
}

# R11: allowed days after the delivery day (delivery day itself is day 0).
# fresh = 1 day; every other category = 7 days (an unknown category never
# gets a window, because it is not a key here — refunds refuse safely).
_DAY_WINDOW = {"fresh": 1, "default": 7}

# R16: the closed lists for tickets — exactly six categories and four
# priorities. Anything else is refused, never guessed (G10: rules in code).
_TICKET_CATEGORIES = frozenset(
    {"order_status", "refund", "delivery_problem",
     "product_question", "complaint", "other"}
)
_TICKET_PRIORITIES = frozenset({"low", "normal", "high", "urgent"})


def _normalize_reason(reason: str) -> str | None:
    """R9: fold capitals, spaces and dashes into the canonical reason.

    `"Wrong item"` and `"wrong-item"` both become `wrong_item`; anything
    that is not one of the six reasons returns `None` (refused).
    """
    if not isinstance(reason, str):
        return None
    cleaned = reason.strip().lower().replace(" ", "_").replace("-", "_")
    return cleaned if cleaned in _REFUND_REASONS else None


def normalize_order_id(text: str) -> str | None:
    """Turn a customer-typed order ID into the canonical `QB-1001` form (R1).

    Accepts the casual forms real customers use: `qb1001`, `QB 1001`,
    `#qb-1001`, `##QB-1001`, extra spaces, any capitals.

    Args:
        text: any text the customer typed.

    Returns:
        `"QB-1001"` (QB, dash, 4 digits) or `None` when the text is not an
        order ID — `None` means "not found", never a guess.
    """
    if not isinstance(text, str):
        return None
    # Clean: trim, drop chat-style "#" prefixes, remove spaces, ignore case.
    cleaned = text.strip().lstrip("#").strip().replace(" ", "").lower()
    match = _ORDER_ID_RE.match(cleaned)
    if match is None:
        return None
    # Rebuild in the canonical form instead of trusting the user's dashes.
    return f"QB-{match.group(1)}"


def _load_json(path: Path) -> list:
    """Read a data file, with a clear error naming the file (never a bare crash)."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"Data file not found: {path}") from None
    except json.JSONDecodeError as exc:
        raise ValueError(f"Data file is not valid JSON: {path} ({exc})") from None


def _mask_phone(phone: str) -> str:
    """R3: show only the first 4 and last 2 digits, e.g. `0300-*****67`.

    A phone too short to mask safely becomes `[PHONE]` instead of a guess.
    """
    digits = re.sub(r"\D", "", phone or "")
    if len(digits) < 6:
        return "[PHONE]"
    return f"{digits[:4]}-*****{digits[-2:]}"


class Store:
    """Order, product, refund and ticket tools for one store (R1-R18).

    Each instance loads the order and product data once. Memory-only stores
    start with empty tickets and refunds (R18). Stores opened on the same
    SQLite file share the refund ledger (X3).
    """

    def __init__(self, data_dir: str = "data", today: str | None = None,
                 db_path: str | Path | None = None):
        """Load orders and products from `data_dir`.

        Args:
            data_dir: folder holding `orders.json` and `products.json`.
            today: store date like `"2026-12-21"`; `None` uses `store_today()`
                from the settings (the refund day counting of R11 uses it).
            db_path: optional SQLite file for Phase 2 persistence (X3, R13).
                With it, Phase 1 tickets and refunds are saved and loaded
                again by a new `Store` using the same file. Without it,
                everything stays in memory exactly as in Phase 1.
        """
        data_path = Path(data_dir)
        self._today = today if today is not None else store_today()
        orders = _load_json(data_path / "orders.json")
        products = _load_json(data_path / "products.json")

        # Index orders by ID and products by lower-case SKU (SKUs are
        # case-insensitive, R8), for fast lookups later.
        self._orders: dict[str, dict] = {o["order_id"]: o for o in orders}
        self._products: dict[str, dict] = {p["sku"].lower(): p for p in products}

        # Per-store state (R18): starts empty, own counters for T-0001 / RF-0001.
        self._tickets: list[dict] = []
        self._refunds: list[dict] = []
        self._next_ticket = 1
        self._next_refund = 1
        self._write_lock = threading.RLock()
        self._db: sqlite3.Connection | None = None
        self._db_path = str(db_path) if db_path is not None else None
        if self._db_path is not None:
            self._open_database(self._db_path)

    def _open_database(self, db_path: str) -> None:
        """Open the SQLite file and load this store's saved tickets and refunds (X3)."""
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(db_path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS store_refunds (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                refund_id TEXT NOT NULL UNIQUE,
                order_id TEXT NOT NULL,
                sku TEXT NOT NULL,
                reason TEXT NOT NULL,
                amount INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS store_tickets (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_id TEXT NOT NULL UNIQUE,
                summary TEXT NOT NULL,
                category TEXT NOT NULL,
                priority TEXT NOT NULL,
                order_id TEXT
            );
            """
        )
        self._db.commit()
        ticket_rows = self._db.execute(
            "SELECT ticket_id, summary, category, priority, order_id "
            "FROM store_tickets ORDER BY seq"
        ).fetchall()
        self._tickets = [
            {
                "ticket_id": row["ticket_id"],
                "summary": row["summary"],
                "category": row["category"],
                "priority": row["priority"],
                "order_id": row["order_id"],
            }
            for row in ticket_rows
        ]
        # X3/R13: continue the counters after the saved numbers, never reuse one.
        self._next_ticket = self._next_number([t["ticket_id"] for t in self._tickets], "T-")

    @staticmethod
    def _next_number(ids: list[str], prefix: str) -> int:
        """Return one more than the largest numeric suffix after `prefix`."""
        highest = 0
        for value in ids:
            if value.startswith(prefix):
                try:
                    highest = max(highest, int(value[len(prefix):]))
                except ValueError:
                    continue
        return highest + 1

    def _save_refund(self, refund: dict) -> None:
        """Persist one refund row when a database was configured (X3)."""
        if self._db is None:
            return
        self._db.execute(
            "INSERT INTO store_refunds (refund_id, order_id, sku, reason, amount) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                refund["refund_id"],
                refund["order_id"],
                refund["sku"],
                refund["reason"],
                refund["amount"],
            ),
        )

    def _save_ticket(self, ticket: dict) -> None:
        """Persist one Phase 1 ticket row when a database was configured (X3)."""
        if self._db is None:
            return
        self._db.execute(
            "INSERT INTO store_tickets "
            "(ticket_id, summary, category, priority, order_id) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                ticket["ticket_id"],
                ticket["summary"],
                ticket["category"],
                ticket["priority"],
                ticket["order_id"],
            ),
        )
        self._db.commit()

    def close(self) -> None:
        """Close the SQLite connection if one is open."""
        with self._write_lock:
            if self._db is not None:
                self._db.close()
                self._db = None

    def get_order(self, order_id: str) -> dict | None:
        """Look up an order given in any form (`qb1001`, `QB 1001`, ...) (R1-R4).

        Returns a fresh dict each call (callers can never mutate our data):
        all fields from R2, phone masked to first 4 + last 2 digits (R3),
        personal data in the note hidden (R4), items joined with product name
        and category plus `line_total = qty * price` (R12).

        Returns:
            The order dict, or `None` when the text is not an order ID or the
            order does not exist — `None` means "not found", never a guess.
        """
        canonical = normalize_order_id(order_id)
        if canonical is None:
            return None
        raw = self._orders.get(canonical)
        if raw is None:
            return None

        items = []
        for item in raw["items"]:
            # Join with products.json; a SKU missing there keeps its ID with
            # empty name/category instead of crashing (plan: risk table).
            product = self._products.get(item["sku"].lower(), {})
            items.append({
                "sku": item["sku"],
                "name": product.get("name", ""),
                "category": product.get("category", ""),
                "qty": item["qty"],
                "price": item["price"],
                "line_total": item["qty"] * item["price"],  # R12
            })

        return {
            "order_id": raw["order_id"],
            "customer_name": raw["customer_name"],
            "phone": _mask_phone(raw["phone"]),           # R3
            "area": raw["area"],
            "note": mask_pii(raw.get("note", "")),        # R4 (R5 labels)
            "status": raw["status"],
            "placed_on": raw["placed_on"],
            "delivered_on": raw.get("delivered_on"),
            "items": items,
            "delivery_fee": raw["delivery_fee"],
            "total": raw["total"],
        }

    def find_products(self, query: str) -> list[dict]:
        """Search products by part of the name or the SKU (R6).

        Case-insensitive, partial matches, at most 5 results — each with
        `sku`, `name`, `category`, `price` and `in_stock`. An empty search
        finds nothing (R6-c), it never dumps the whole catalogue.

        Args:
            query: any text the staff typed.

        Returns:
            List of product dicts (0 to 5), in catalogue order.
        """
        if not isinstance(query, str):
            return []
        needle = query.strip().lower()
        if not needle:  # R6-c: empty or blank search finds nothing
            return []

        results = []
        # self._products keeps the file's order, so results are stable.
        for product in self._products.values():
            if needle in product["name"].lower() or needle in product["sku"].lower():
                results.append({
                    "sku": product["sku"],
                    "name": product["name"],
                    "category": product["category"],
                    "price": product["price"],
                    "in_stock": product["in_stock"],
                })
                if len(results) == 5:  # R6: at most 5 results
                    break
        return results

    def check_refund(self, order_id: str, sku: str, reason: str) -> dict:
        """Say whether one item line can be refunded, and for how much (R7-R13).

        Every rule is checked in plain Python, in order — the model's word is
        never trusted with money (R14, G10):
        R7 delivered only → R8 SKU in this order → R9 reason allowed →
        R10 reason fits the category → R11 day limit → R13 not already
        refunded. The amount is qty x price (R12), never the delivery fee.

        Args:
            order_id: order ID in any form (`qb1001`, `QB-1001`, ...).
            sku: item SKU, case-insensitive.
            reason: one of the six reasons; capitals, spaces or dashes are
                fine ("Wrong item" == `wrong_item`, R9).

        Returns:
            `{"eligible": bool, "amount": int, "message": str}` — amount is 0
            whenever not eligible. Never raises for bad input (R28).
        """
        # --- R7: only delivered orders; an unknown order is never a guess ---
        canonical = normalize_order_id(order_id)
        raw = self._orders.get(canonical) if canonical else None
        if raw is None:
            return {"eligible": False, "amount": 0, "message": "order not found"}
        if raw.get("status") != "delivered":
            return {"eligible": False, "amount": 0,
                    "message": "only delivered orders can be refunded"}

        # --- R8: the SKU must belong to this order (case-insensitive) ---
        sku_wanted = (sku or "").strip().lower()
        line = next(
            (item for item in raw["items"] if item["sku"].lower() == sku_wanted),
            None,
        )
        if line is None:
            return {"eligible": False, "amount": 0,
                    "message": "that item is not in this order"}

        # --- R9: only the six allowed reasons, after normalising ---
        clean_reason = _normalize_reason(reason)
        if clean_reason is None:
            return {"eligible": False, "amount": 0, "message": "reason not allowed"}

        # --- R10: the reason must fit the product's category ---
        category = self._products.get(line["sku"].lower(), {}).get("category", "")
        if category not in _REASON_CATEGORIES[clean_reason]:
            return {"eligible": False, "amount": 0,
                    "message": f"reason '{clean_reason}' does not fit {category} items"}

        # --- R11: day limit from the delivery day (delivery day = day 0) ---
        delivered = raw.get("delivered_on")
        try:
            days = (date.fromisoformat(self._today)
                    - date.fromisoformat(delivered)).days
        except (TypeError, ValueError):
            # Missing or malformed date: refuse, never guess (plan risk table)
            return {"eligible": False, "amount": 0, "message": "delivery date unknown"}
        window = _DAY_WINDOW.get(category, _DAY_WINDOW["default"])  # fresh 1, rest 7
        if days < 0 or days > window:
            return {"eligible": False, "amount": 0, "message": "refund window has passed"}

        # --- R13: each item line only once (tracked per order+sku, since a
        # refund record stores the SKU, see contract list_refunds) ---
        if self._already_refunded(raw["order_id"], line["sku"]):
            return {"eligible": False, "amount": 0,
                    "message": "this item was already refunded"}

        # --- R12: qty x price of the line; the delivery fee is never included ---
        amount = line["qty"] * line["price"]
        return {"eligible": True, "amount": amount, "message": "refund allowed"}

    def issue_refund(self, order_id: str, sku: str, reason: str) -> dict:
        """Pay a refund for one item line — every rule re-checked first (R14).

        We never trust an earlier answer or the AI: `check_refund` runs again
        from the start (R7-R13). A refused attempt returns an error and uses
        NO refund number (R14); only a paid refund takes the next `RF-0001`.

        Args:
            order_id: order ID in any form.
            sku: item SKU, case-insensitive.
            reason: one of the six reasons (R9 spelling rules apply).

        Returns:
            `{"ok": True, "refund_id": "RF-0001", "amount": int}` or
            `{"ok": False, "error": str}` — never raises (R28).
        """
        with self._write_lock:
            if self._db is None:
                return self._issue_refund(order_id, sku, reason)
            try:
                with self._db:
                    # R13/R14: serialize the eligibility check and write across the API and CLI.
                    self._db.execute("BEGIN IMMEDIATE")
                    return self._issue_refund(order_id, sku, reason)
            except sqlite3.Error:
                return {"ok": False, "error": "Could not save the refund. Please try again."}

    def _already_refunded(self, order_id: str, sku: str) -> bool:
        """Read the current refund ledger, including writes from the staff CLI."""
        with self._write_lock:
            if self._db is not None:
                return self._db.execute(
                    "SELECT 1 FROM store_refunds WHERE order_id = ? AND sku = ? COLLATE NOCASE",
                    (order_id, sku),
                ).fetchone() is not None
            return any(
                refund["order_id"] == order_id and refund["sku"].lower() == sku.lower()
                for refund in self._refunds
            )

    def _issue_refund(self, order_id: str, sku: str, reason: str) -> dict:
        """Recheck eligibility and record the refund under the caller's write lock."""
        verdict = self.check_refund(order_id, sku, reason)
        if not verdict["eligible"]:
            return {"ok": False, "error": verdict["message"]}

        # The rules passed, so the order and line exist — look them up again
        # for the record we store.
        canonical = normalize_order_id(order_id)
        raw = self._orders[canonical]
        sku_wanted = sku.strip().lower()
        line = next(
            item for item in raw["items"] if item["sku"].lower() == sku_wanted
        )

        # R14/R17-style numbering: RF-0001, RF-0002, ... Only a successful
        # refund advances the counter, so refused attempts consume no number.
        next_number = self._next_refund
        if self._db is not None:
            ids = self._db.execute("SELECT refund_id FROM store_refunds")
            next_number = self._next_number([row["refund_id"] for row in ids], "RF-")
        refund = {
            "refund_id": f"RF-{next_number:04d}",
            "order_id": raw["order_id"],
            "sku": line["sku"],
            "reason": _normalize_reason(reason),
            "amount": verdict["amount"],  # R12: qty x price, no delivery fee
        }
        if self._db is None:
            self._refunds.append(refund)
            self._next_refund += 1
        else:
            self._save_refund(refund)

        return {"ok": True, "refund_id": refund["refund_id"],
                "amount": refund["amount"]}

    def create_ticket(self, summary: str, category: str, priority: str,
                      order_id: str | None = None) -> dict:
        """Create a staff ticket, numbered `T-0001`, `T-0002`, ... (R15-R17).

        Validation runs in plain Python, never trusted to the model (G10):
        the summary is 1-200 characters after trimming (R15), category and
        priority must come from the closed R16 lists, and a given order ID
        must exist (R15) — normalized first, so `qb1001` counts as QB-1001.
        A refused attempt stores nothing and takes no ticket number.

        Args:
            summary: one line describing the problem (1 to 200 characters).
            category: one of the six R16 categories (`refund`, `complaint`, ...).
            priority: one of the four R16 priorities (`low` ... `urgent`).
            order_id: optional order ID in any casual form; `None` or blank
                means "no order linked" (the field is optional, R15).

        Returns:
            `{"ok": True, "ticket_id": "T-0001"}` or
            `{"ok": False, "error": str}` — never raises (R28).
        """
        # --- R15: summary length, measured after trimming chat-style space ---
        if not isinstance(summary, str) or not summary.strip():
            return {"ok": False, "error": "summary must be 1 to 200 characters"}
        clean_summary = summary.strip()
        if len(clean_summary) > 200:
            return {"ok": False, "error": "summary must be 1 to 200 characters"}

        # --- R16: closed lists; a non-str (unhashable input included) is refused ---
        if not isinstance(category, str) or category not in _TICKET_CATEGORIES:
            return {"ok": False, "error": "unknown ticket category"}
        if not isinstance(priority, str) or priority not in _TICKET_PRIORITIES:
            return {"ok": False, "error": "unknown ticket priority"}

        # --- R15: a given order ID must exist. None and blank mean "no order";
        # any other value goes through the R1 boundary (normalize) first, so
        # junk like "hello" and unknown IDs like "QB-9999" are both refused ---
        canonical: str | None = None
        if order_id is not None and (not isinstance(order_id, str)
                                     or order_id.strip()):
            canonical = normalize_order_id(order_id)
            if canonical is None or canonical not in self._orders:
                return {"ok": False, "error": "order not found"}

        with self._write_lock:
            ticket = {
                "ticket_id": f"T-{self._next_ticket:04d}",
                "summary": clean_summary,
                "category": category,
                "priority": priority,
                "order_id": canonical,
            }
            self._save_ticket(ticket)  # X3: Phase 1 tickets survive a restart too
            self._tickets.append(ticket)
            self._next_ticket += 1
        return {"ok": True, "ticket_id": ticket["ticket_id"]}

    def list_tickets(self) -> list[dict]:
        """This store's tickets in creation order (R18), five contract fields.

        Returns fresh dicts each call (TECH-REQUIREMENTS section 4):
        `ticket_id`, `summary`, `category`, `priority`, `order_id` — so a
        caller can never mutate the store's own state.
        """
        return [dict(ticket) for ticket in self._tickets]

    def list_refunds(self) -> list[dict]:
        """This store's refunds in issue order (R18), five contract fields.

        Returns fresh dicts each call (TECH-REQUIREMENTS section 4):
        `refund_id`, `order_id`, `sku`, `reason`, `amount`.
        """
        with self._write_lock:
            if self._db is None:
                return [dict(refund) for refund in self._refunds]
            rows = self._db.execute(
                "SELECT refund_id, order_id, sku, reason, amount FROM store_refunds ORDER BY seq"
            )
            return [dict(row) for row in rows]
