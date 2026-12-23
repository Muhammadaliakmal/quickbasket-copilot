"""Shared test fixtures.

Tests never need a local `.env` (TECH-REQUIREMENTS S7 / AGENTS.md section 9):
the store date is pinned for every test, so results are identical on any
machine and in CI — no dependency on real files or the real clock.
"""
from collections.abc import Iterator
from contextlib import closing

import pytest

from copilot.tickets import TicketDesk


@pytest.fixture(autouse=True)
def fixed_store_today(monkeypatch):
    """Pin STORE_TODAY to the project's fixed date (CLIENT-BRIEF: 21 Dec 2026)."""
    monkeypatch.setenv("STORE_TODAY", "2026-12-21")


@pytest.fixture
def desk() -> Iterator[TicketDesk]:
    """Give customer tests an isolated ticket database and close it at teardown."""
    with closing(TicketDesk(":memory:")) as ticket_desk:
        yield ticket_desk
