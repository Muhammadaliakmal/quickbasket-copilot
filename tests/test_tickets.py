"""Tests for Feature 6: tickets, handover and the staff desk (T1-T13, X3, X4).

Every test runs offline with an in-memory or temporary SQLite file, a scripted
`FakeChatModel` for triage and a temporary log path; no model key or network
is needed.
"""
import json

import pytest

from copilot.customer_agent import (
    CUSTOMER_TOOL_NAMES,
    create_customer_ticket,
)
from copilot.store import Store
from copilot.tickets import (
    MOVES,
    REASONS,
    STATUSES,
    TicketDesk,
    approve_refund_ticket,
    detect_handover,
    reject_refund_ticket,
)
from tests.fakes import FakeChatModel


def _log_lines(path):
    """Read a JSONL log file into a list of dicts (empty list if missing)."""
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


@pytest.fixture
def desk():
    """An in-memory ticket desk, closed after the test."""
    active = TicketDesk(":memory:")
    try:
        yield active
    finally:
        active.close()


def test_T1_ticket_desk_saves_to_sqlite_and_continues_numbering(tmp_path):
    """T1: tickets survive closing and reopening the SQLite file; T-0002 is next."""
    db_path = tmp_path / "tickets.db"
    first = TicketDesk(db_path)
    created = first.create("C-101", "asked_for_human", "Please call me back")
    assert created["ticket_id"] == "T-0001"
    first.close()

    reopened = TicketDesk(db_path)
    try:
        ticket = reopened.get("T-0001")
        assert ticket is not None
        assert ticket["summary"] == "Please call me back"
        second = reopened.create("C-102", "not_found", "Gift cards question")
        assert second["ticket_id"] == "T-0002"
    finally:
        reopened.close()


def test_X3_refunds_and_tickets_survive_restart_and_keep_counters(tmp_path):
    """X3/R13: refunds and tickets in one DB file survive a restart; rules still hold."""
    db_path = tmp_path / "quickbasket.db"
    store = Store(db_path=db_path)
    desk = TicketDesk(db_path=db_path)
    try:
        refund = store.issue_refund("QB-1001", "F-102", "damaged")
        assert refund["ok"] is True and refund["refund_id"] == "RF-0001"
        ticket = desk.create("C-101", "not_found", "Something missing")
        assert ticket["ticket_id"] == "T-0001"
    finally:
        store.close()
        desk.close()

    reopened_store = Store(db_path=db_path)
    reopened_desk = TicketDesk(db_path=db_path)
    try:
        again = reopened_store.check_refund("QB-1001", "F-102", "damaged")
        assert again["eligible"] is False
        assert "already refunded" in again["message"]
        second_refund = reopened_store.issue_refund("QB-1001", "G-201", "damaged")
        assert second_refund["ok"] is True
        assert second_refund["refund_id"] == "RF-0002"
        assert len(reopened_store.list_refunds()) == 2
        assert reopened_desk.get("T-0001")["summary"] == "Something missing"
        assert reopened_desk.create("C-102", "not_found", "Another")["ticket_id"] == "T-0002"
    finally:
        reopened_store.close()
        reopened_desk.close()


def test_T2_ticket_has_every_field_and_masks_personal_data(desk):
    """T2/T6: every ticket field exists, priority is raised and PII is masked."""
    result = desk.create(
        "C-101",
        "refund_review",
        "Refund for G-201, call 0300-1234567",
        category="refund",
        priority="normal",
        order_id="qb-1001",
        chat_summary="Mail the receipt to ayesha@example.com",
        refund={"sku": "G-201", "amount": 2350, "refund_reason": "damaged"},
    )
    assert result["ok"] is True
    ticket = desk.get(result["ticket_id"])
    assert set(ticket) == {
        "ticket_id", "customer_id", "order_id", "category", "priority",
        "status", "reason", "summary", "chat_summary", "created_at",
        "updated_at", "staff_reply", "internal_note", "sku", "amount",
        "refund_reason",
    }
    assert ticket["priority"] == "high"  # higher of REASONS and given normal
    assert ticket["order_id"] == "QB-1001"
    assert ticket["status"] == "open"
    assert ticket["category"] == "refund"
    assert ticket["sku"] == "G-201"
    assert ticket["amount"] == 2350
    assert ticket["refund_reason"] == "damaged"
    assert "[PHONE]" in ticket["summary"]
    assert "0300-1234567" not in ticket["summary"]
    assert "[EMAIL]" in ticket["chat_summary"]
    assert "ayesha@example.com" not in ticket["chat_summary"]
    assert ticket["created_at"] and ticket["updated_at"]


def test_T2_summary_must_be_between_1_and_200_characters(desk):
    """T2: a blank or too-long summary is refused and stores nothing."""
    assert desk.create("C-101", "not_found", "   ")["ok"] is False
    assert desk.create("C-101", "not_found", "x" * 201)["ok"] is False
    assert desk.create("C-101", "unknown_reason", "Hi")["ok"] is False
    assert desk.open_tickets() == []


def test_T3_statuses_and_allowed_moves_match_the_contract_table(desk):
    """T3: only the allowed status changes work and closed is final."""
    assert STATUSES == (
        "open", "in_progress", "waiting_on_customer", "resolved", "closed",
    )
    assert MOVES == {
        "open": ("in_progress", "waiting_on_customer", "resolved"),
        "in_progress": ("waiting_on_customer", "resolved"),
        "waiting_on_customer": ("in_progress", "resolved"),
        "resolved": ("closed", "in_progress"),
        "closed": (),
    }
    ticket_id = desk.create("C-101", "not_found", "Question")["ticket_id"]
    assert desk.set_status(ticket_id, "closed")["ok"] is False
    assert desk.set_status(ticket_id, "in_progress")["ok"] is True
    assert desk.set_status(ticket_id, "open")["ok"] is False
    assert desk.set_status(ticket_id, "waiting_on_customer")["ok"] is True
    assert desk.set_status(ticket_id, "resolved")["ok"] is True
    assert desk.set_status(ticket_id, "closed")["ok"] is True
    for status in STATUSES:
        assert desk.set_status(ticket_id, status)["ok"] is False
    assert desk.set_status(ticket_id, "nonsense")["ok"] is False
    assert desk.set_status("T-9999", "resolved")["ok"] is False


def test_T4_reasons_have_exact_default_priorities(desk):
    """T4: REASONS matches the contract and safety always wins as urgent."""
    assert REASONS == {
        "not_found": "normal",
        "asked_for_human": "normal",
        "refund_review": "high",
        "safety": "urgent",
        "legal": "high",
        "chat_flagged": "high",
        "tool_error": "normal",
    }
    safety = desk.create(
        "C-101", "safety", "There is smoke", priority="low"
    )
    legal = desk.create("C-102", "legal", "I will call a lawyer", priority="low")
    normal = desk.create("C-103", "not_found", "No answer found", priority="urgent")
    assert desk.get(safety["ticket_id"])["priority"] == "urgent"
    assert desk.get(legal["ticket_id"])["priority"] == "high"
    assert desk.get(normal["ticket_id"])["priority"] == "urgent"


def test_T4_detect_handover_checks_safety_then_legal_then_person():
    """T4/T5/R21/R22: order is safety, legal, asked_for_human; whole words only."""
    assert detect_handover("There is a fire! I will also call my lawyer") == "safety"
    assert detect_handover("I will call my lawyer and post on Facebook") == "legal"
    assert detect_handover("Can I speak to a manager?") == "asked_for_human"
    assert detect_handover("My order was delayed") is None
    assert detect_handover("I was shocked by the delay") is None
    assert detect_handover("") is None
    assert detect_handover("aag lag gayi hai") == "safety"
    assert detect_handover("police complaint") == "legal"


def test_T5_every_person_phrase_matches_with_capitals_and_extra_spaces():
    """T5: all ten phrases match regardless of capitals or repeated spaces."""
    phrases = (
        "human", "real person", "talk to someone", "talk to a person",
        "customer care", "manager", "agent se baat", "insaan se baat",
        "kisi se baat", "banday se baat",
    )
    for phrase in phrases:
        shouted = "   ".join(part.upper() for part in phrase.split())
        assert detect_handover(f"Please, {shouted}!") == "asked_for_human", phrase
    assert detect_handover("I want to talk to a real    person") == "asked_for_human"


def test_T6_new_ticket_is_triaged_and_higher_priority_is_kept(tmp_path):
    """T6/X4: triage sets category/summary; the higher priority is kept."""
    log_path = tmp_path / "copilot.jsonl"
    model = FakeChatModel(structured=[{
        "category": "refund",
        "priority": "urgent",
        "language": "roman_urdu",
        "order_id": "QB-1001",
        "summary": "Damaged item refund request",
        "needs_human": True,
    }])
    desk = TicketDesk(":memory:")
    try:
        result = create_customer_ticket(
            desk,
            model,
            log_path,
            "C-101",
            "not_found",
            "Mera item kharab aaya hai order QB-1001",
        )
        assert result["ok"] is True
        ticket = desk.get(result["ticket_id"])
        assert ticket["category"] == "refund"
        assert ticket["priority"] == "urgent"
        assert ticket["order_id"] == "QB-1001"
        assert ticket["summary"] == "Damaged item refund request"
        events = _log_lines(log_path)
        assert [event["event"] for event in events] == [
            "ticket_created", "escalated",
        ]
        created = events[0]
        assert created["level"] == "INFO"
        assert created["ticket_id"] == ticket["ticket_id"]
        assert created["reason"] == "not_found"
        assert created["priority"] == "urgent"
        assert created["customer_id"] == "C-101"
        assert events[1]["reason"] == "not_found"
    finally:
        desk.close()


def test_T6_triage_failure_still_creates_ticket_with_defaults(tmp_path):
    """T6/X4: a broken triage never loses the ticket; reason defaults are used."""
    log_path = tmp_path / "copilot.jsonl"
    model = FakeChatModel()  # no structured replies: triage raises
    desk = TicketDesk(":memory:")
    try:
        result = create_customer_ticket(
            desk,
            model,
            log_path,
            "C-101",
            "asked_for_human",
            "Please connect me with a person",
        )
        assert result["ok"] is True
        ticket = desk.get(result["ticket_id"])
        assert ticket["category"] == "other"
        assert ticket["priority"] == "normal"
        assert ticket["summary"] == "Please connect me with a person"
        assert any(event["event"] == "ticket_created" for event in _log_lines(log_path))
    finally:
        desk.close()


def test_T7_second_active_handover_same_order_adds_note_and_same_ticket(desk):
    """T7: a second active ticket for the same order returns the same number."""
    first = desk.create(
        "C-101", "not_found", "Question about QB-1001", order_id="QB-1001"
    )
    second = desk.create(
        "C-101", "asked_for_human", "Still need help with QB-1001", order_id="QB-1001"
    )
    assert second["ticket_id"] == first["ticket_id"]
    assert second["existing"] is True
    ticket = desk.get(first["ticket_id"])
    assert "Customer contacted again" in ticket["internal_note"]
    assert "Still need help" in ticket["internal_note"]

    other_customer = desk.create(
        "C-102", "not_found", "Question about QB-1001", order_id="QB-1001"
    )
    assert other_customer["ticket_id"] != first["ticket_id"]
    assert other_customer["existing"] is False
    assert len(desk.open_tickets()) == 2

    desk.set_status(first["ticket_id"], "resolved")
    fresh = desk.create(
        "C-101", "not_found", "New issue on QB-1001", order_id="QB-1001"
    )
    assert fresh["ticket_id"] != first["ticket_id"]
    assert fresh["existing"] is False


def test_T7_second_handover_without_order_uses_same_reason(desk):
    """T7: without an order, the same customer and reason share one ticket."""
    first = desk.create("C-101", "asked_for_human", "Call me")
    same = desk.create("C-101", "asked_for_human", "Call me again")
    different_reason = desk.create("C-101", "not_found", "No help page")
    different_customer = desk.create("C-102", "asked_for_human", "Call me")
    assert same["ticket_id"] == first["ticket_id"]
    assert same["existing"] is True
    assert different_reason["ticket_id"] != first["ticket_id"]
    assert different_customer["ticket_id"] != first["ticket_id"]
    assert "Call me again" in desk.get(first["ticket_id"])["internal_note"]


def test_T7_T8_existing_order_ticket_can_be_approved_for_refund(desk):
    """T7/T8: keep one ticket for the order and retain the item staff must review."""
    with_refund = {"sku": "G-201", "amount": 2350, "refund_reason": "damaged"}
    existing = desk.create(
        "C-101", "asked_for_human", "Please help with my order", order_id="QB-1001"
    )
    refund = desk.create(
        "C-101", "refund_review", "Refund requested", order_id="QB-1001", refund=with_refund
    )
    ticket_id = existing["ticket_id"]
    assert refund == {"ok": True, "ticket_id": ticket_id, "status": "open", "existing": True}
    assert desk.get(ticket_id)["priority"] == "high"
    assert len(desk.open_tickets()) == 1
    assert approve_refund_ticket(desk, Store(), ticket_id)["amount"] == 2350


def test_X3_live_store_reads_refunds_from_another_connection(tmp_path):
    """R13/R14: the web process sees staff refunds and keeps the same ID sequence."""
    path = tmp_path / "quickbasket.db"
    web_store = Store(db_path=path)
    staff_store = Store(db_path=path)
    try:
        first = staff_store.issue_refund("QB-1001", "F-102", "damaged")
        assert first["refund_id"] == "RF-0001"
        assert web_store.check_refund("QB-1001", "f-102", "damaged")["eligible"] is False
        assert web_store.issue_refund("QB-1001", "F-102", "damaged")["ok"] is False
        second = web_store.issue_refund("QB-1001", "G-201", "damaged")
        assert second["refund_id"] == "RF-0002"
        assert staff_store.list_refunds() == web_store.list_refunds()
    finally:
        staff_store.close()
        web_store.close()


def test_T10_for_customer_shows_only_own_tickets_and_five_fields(desk):
    """T10: customers see only ticket_id, status, summary, order_id, staff_reply."""
    own = desk.create("C-101", "not_found", "My ticket", order_id="QB-1001")
    other = desk.create("C-102", "not_found", "Other ticket", order_id="QB-1002")
    desk.add_note(own["ticket_id"], "Private internal note")
    desk.reply(own["ticket_id"], "We are checking")

    tickets = desk.for_customer("C-101")
    assert len(tickets) == 1
    assert set(tickets[0]) == {
        "ticket_id", "status", "summary", "order_id", "staff_reply",
    }
    assert tickets[0]["ticket_id"] == own["ticket_id"]
    assert tickets[0]["status"] == "waiting_on_customer"
    assert tickets[0]["staff_reply"] == "We are checking"
    assert all(t["ticket_id"] != other["ticket_id"] for t in tickets)
    assert "Private internal note" not in json.dumps(tickets)


def test_T11_open_tickets_are_urgent_first_then_oldest(desk):
    """T11: open tickets hide resolved/closed and sort urgent first, oldest next."""
    first = desk.create("C-101", "not_found", "First normal")
    urgent = desk.create("C-102", "safety", "Smoke from charger")
    third = desk.create("C-103", "legal", "Lawyer complaint")
    resolved = desk.create("C-104", "not_found", "Done already")
    desk.set_status(resolved["ticket_id"], "resolved")

    open_ids = [ticket["ticket_id"] for ticket in desk.open_tickets()]
    assert urgent["ticket_id"] in open_ids
    assert resolved["ticket_id"] not in open_ids
    assert open_ids[0] == urgent["ticket_id"]
    assert open_ids.index(first["ticket_id"]) < open_ids.index(third["ticket_id"])


def test_T11_reply_sets_waiting_on_customer_and_masks_personal_data(desk):
    """T11: reply stores masked text and moves the ticket to waiting_on_customer."""
    ticket_id = desk.create("C-101", "not_found", "Need help")["ticket_id"]
    result = desk.reply(ticket_id, "Rider will call 0300-1234567 soon")
    assert result["ok"] is True
    ticket = desk.get(ticket_id)
    assert ticket["status"] == "waiting_on_customer"
    assert "[PHONE]" in ticket["staff_reply"]
    assert "0300-1234567" not in ticket["staff_reply"]
    assert desk.reply(ticket_id, "   ")["ok"] is False
    desk.set_status(ticket_id, "resolved")
    desk.set_status(ticket_id, "closed")
    assert desk.reply(ticket_id, "One more thing")["ok"] is False


def test_T11_approve_refund_ticket_pays_once_and_resolves(desk):
    """T11: approving a refund ticket re-checks rules, pays and resolves it."""
    store = Store()
    ticket_id = desk.create(
        "C-101",
        "refund_review",
        "Refund review for G-201 in QB-1001",
        category="refund",
        priority="high",
        order_id="QB-1001",
        refund={"sku": "G-201", "amount": 2350, "refund_reason": "damaged"},
    )["ticket_id"]

    result = approve_refund_ticket(desk, store, ticket_id)
    assert result["ok"] is True
    assert result["refund_id"] == "RF-0001"
    assert result["amount"] == 2350
    assert desk.get(ticket_id)["status"] == "resolved"
    assert len(store.list_refunds()) == 1

    again = approve_refund_ticket(desk, store, ticket_id)
    assert again["ok"] is False
    assert len(store.list_refunds()) == 1


def test_T11_approve_rechecks_rules_and_pays_nothing_if_no_longer_eligible(desk):
    """T11/R14: if the item is already refunded, approval pays nothing."""
    store = Store()
    ticket_id = desk.create(
        "C-101",
        "refund_review",
        "Refund review for G-201 in QB-1001",
        category="refund",
        priority="high",
        order_id="QB-1001",
        refund={"sku": "G-201", "amount": 2350, "refund_reason": "damaged"},
    )["ticket_id"]
    direct = store.issue_refund("QB-1001", "G-201", "damaged")
    assert direct["ok"] is True

    result = approve_refund_ticket(desk, store, ticket_id)
    assert result["ok"] is False
    assert "already refunded" in result["error"]
    assert len(store.list_refunds()) == 1
    assert desk.get(ticket_id)["status"] == "open"


def test_T11_reject_refund_ticket_stores_reason_and_resolves(desk):
    """T11: rejecting saves the staff reply and resolves the refund ticket."""
    ticket_id = desk.create(
        "C-101",
        "refund_review",
        "Refund review for F-102 in QB-1001",
        category="refund",
        order_id="QB-1001",
        refund={"sku": "F-102", "amount": 520, "refund_reason": "damaged"},
    )["ticket_id"]
    result = reject_refund_ticket(desk, ticket_id, "Outside the return window")
    assert result["ok"] is True
    ticket = desk.get(ticket_id)
    assert ticket["status"] == "resolved"
    assert ticket["staff_reply"] == "Outside the return window"
    assert reject_refund_ticket(desk, ticket_id, "Again")["ok"] is False

    plain = desk.create("C-102", "not_found", "Not a refund")["ticket_id"]
    assert reject_refund_ticket(desk, plain, "No")["ok"] is False


def test_T12_ticket_log_events_have_required_keys_and_levels(tmp_path):
    """T12: ticket_created, escalated and refund_ticket carry the contract keys."""
    log_path = tmp_path / "copilot.jsonl"
    model = FakeChatModel()
    desk = TicketDesk(":memory:")
    try:
        ticket = create_customer_ticket(
            desk, model, log_path, "C-101", "refund_review",
            "Refund review for G-201 in QB-1001",
            category="refund", priority="high", order_id="QB-1001",
            refund={"sku": "G-201", "amount": 2350, "refund_reason": "damaged"},
        )
        assert ticket["ok"] is True
        events = _log_lines(log_path)
        by_name = {event["event"]: event for event in events}
        assert set(by_name) == {"ticket_created", "refund_ticket"}
        created = by_name["ticket_created"]
        assert created["level"] == "INFO"
        assert {"ticket_id", "reason", "priority", "customer_id"} <= set(created)
        refund = by_name["refund_ticket"]
        assert refund["level"] == "INFO"
        assert refund["ticket_id"] == ticket["ticket_id"]
        assert refund["amount"] == 2350
        assert "escalated" not in by_name
    finally:
        desk.close()


def test_T13_customer_has_no_approve_or_status_tools():
    """T13: the customer assistant has exactly the 8 tools; none approves or changes status."""
    assert CUSTOMER_TOOL_NAMES == [
        "search_help", "get_my_orders", "get_order", "find_products",
        "check_refund", "request_refund", "create_ticket", "check_my_tickets",
    ]
    assert not any(
        word in name for name in CUSTOMER_TOOL_NAMES
        for word in ("approve", "reject", "status")
    )


def _seed_staff_db(db_path):
    """Create a few tickets in the shared SQLite database for CLI tests."""
    desk = TicketDesk(db_path)
    try:
        normal = desk.create("C-101", "not_found", "Help page missing")
        urgent = desk.create("C-102", "safety", "Spark from kettle")
        refund = desk.create(
            "C-101", "refund_review", "Refund review G-201",
            category="refund", order_id="QB-1001",
            refund={"sku": "G-201", "amount": 2350, "refund_reason": "damaged"},
        )
        return normal["ticket_id"], urgent["ticket_id"], refund["ticket_id"]
    finally:
        desk.close()


def test_T11_staff_cli_lists_shows_replies_and_changes_status(
    tmp_path, monkeypatch, capsys
):
    """T11: `staff tickets/ticket/reply/status` work from the terminal."""
    db_path = tmp_path / "quickbasket.db"
    log_path = tmp_path / "cli.jsonl"
    monkeypatch.setenv("DB_PATH", str(db_path))
    monkeypatch.setattr("copilot.cli.DEFAULT_LOG_PATH", log_path)
    from copilot.cli import main

    normal_id, urgent_id, _refund_id = _seed_staff_db(db_path)

    assert main(["staff", "tickets"]) == 0
    listing = capsys.readouterr().out.strip().splitlines()
    assert listing[0].startswith(urgent_id)
    assert len(listing) == 3

    assert main(["staff", "ticket", normal_id]) == 0
    detail = capsys.readouterr().out
    assert "summary: Help page missing" in detail
    assert "chat_summary:" in detail

    assert main(["staff", "reply", normal_id, "Rider is on the way"]) == 0
    assert "waiting_on_customer" in capsys.readouterr().out
    desk = TicketDesk(db_path)
    try:
        assert desk.get(normal_id)["status"] == "waiting_on_customer"
        assert desk.get(normal_id)["staff_reply"] == "Rider is on the way"
    finally:
        desk.close()

    assert main(["staff", "status", normal_id, "resolved"]) == 0
    assert main(["staff", "status", normal_id, "closed"]) == 0
    capsys.readouterr()
    assert main(["staff", "status", urgent_id, "closed"]) == 1
    assert "Could not change status" in capsys.readouterr().out
    assert main(["staff", "ticket", "T-9999"]) == 1
    assert main(["staff", "reply", urgent_id]) == 1
    assert main(["staff", "nonsense"]) == 1
    assert main(["staff"]) == 1
    capsys.readouterr()

    events = _log_lines(log_path)
    assert any(
        event["event"] == "ticket_updated" and event["status"] == "waiting_on_customer"
        for event in events
    )


def test_T11_staff_cli_approves_and_rejects_refund_tickets(
    tmp_path, monkeypatch, capsys
):
    """T11: `staff approve` pays after re-checking; `staff reject` resolves."""
    db_path = tmp_path / "quickbasket.db"
    log_path = tmp_path / "cli.jsonl"
    monkeypatch.setenv("DB_PATH", str(db_path))
    monkeypatch.setattr("copilot.cli.DEFAULT_LOG_PATH", log_path)
    from copilot.cli import main

    desk = TicketDesk(db_path)
    try:
        approve_id = desk.create(
            "C-101", "refund_review", "Refund review G-201",
            category="refund", order_id="QB-1001",
            refund={"sku": "G-201", "amount": 2350, "refund_reason": "damaged"},
        )["ticket_id"]
        reject_id = desk.create(
            "C-102", "refund_review", "Refund review G-203",
            category="refund", order_id="QB-1002",
            refund={"sku": "G-203", "amount": 1020, "refund_reason": "damaged"},
        )["ticket_id"]
    finally:
        desk.close()

    assert main(["staff", "approve", approve_id]) == 0
    output = capsys.readouterr().out
    assert "Refund RF-0001 paid: Rs 2350" in output

    reopened = TicketDesk(db_path)
    try:
        assert reopened.get(approve_id)["status"] == "resolved"
    finally:
        reopened.close()

    assert main(["staff", "approve", approve_id]) == 1
    assert main(["staff", "reject", reject_id, "Outside the window"]) == 0
    capsys.readouterr()

    reopened = TicketDesk(db_path)
    try:
        rejected = reopened.get(reject_id)
        assert rejected["status"] == "resolved"
        assert rejected["staff_reply"] == "Outside the window"
    finally:
        reopened.close()

    store = Store(db_path=db_path)
    try:
        refunds = store.list_refunds()
        assert len(refunds) == 1
        assert refunds[0]["refund_id"] == "RF-0001"
        assert refunds[0]["amount"] == 2350
    finally:
        store.close()

    events = _log_lines(log_path)
    assert any(event["event"] == "refund_paid" for event in events)
    assert any(event["event"] == "ticket_updated" for event in events)
