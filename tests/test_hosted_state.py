"""Exercise Vercel persistence through the normal API and staff CLI entry points."""

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage

from copilot import api, cli
from copilot.hosted_state import BlobState, Snapshot, StateConflict, unpack
from tests.fakes import FakeChatModel, text, tool_call


@pytest.fixture
def blob(monkeypatch):
    """Use an in-memory HTTP service with the same revision checks as Blob."""
    stored = b""
    revision = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal stored, revision
        assert request.headers["authorization"] == "Bearer vercel_blob_rw_test_secret"
        current = f'"{revision}"'
        if request.method == "GET":
            assert request.url.params["cache"] == "0"
            if revision == 0:
                return httpx.Response(404)
            return httpx.Response(200, content=stored, headers={"etag": current})
        assert request.method == "PUT"
        assert request.headers["x-vercel-blob-access"] == "private"
        if revision and request.headers.get("x-if-match") != current:
            return httpx.Response(412)
        stored = request.content
        revision += 1
        return httpx.Response(200)

    def client() -> BlobState:
        return BlobState("quickbasket.zip", "vercel_blob_rw_test_secret",
                         httpx.Client(transport=httpx.MockTransport(respond)))

    monkeypatch.setattr(api, "configured_blob_state", client)
    monkeypatch.setattr("copilot.hosted_state.configured_blob_state", client)
    return client()


def test_X3_hosted_api_preserves_sessions_chat_tickets_and_refunds(blob, capsys):
    """A fresh worker can continue chat and see the same ledger as the terminal."""
    model = FakeChatModel([
        text("Our team can help."),
        tool_call("request_refund", {"order_id": "QB-1001", "sku": "F-102", "reason": "damaged"}),
        text("The refund was paid."),
        text("I remember your earlier message."),
    ])
    options = {"model": model, "search": object(), "require_auth": False}
    with TestClient(api.create_app(**options)) as first:
        login = first.post("/api/login", json={"customer_id": "C-101", "last4": "4567"})
        assert login.status_code == 200
        token = login.json()["token"]
        headers = {"Authorization": f"Bearer {token}"}
        handover = first.post("/api/chat", headers=headers, json={
            "chat_id": "handover", "message": "I want to talk to a person.",
        })
        assert handover.json()["ticket"]["ticket_id"] == "T-0001"
        refund = first.post("/api/chat", headers=headers, json={
            "chat_id": "refund", "message": "Please refund my damaged milk.",
        })
        assert refund.json()["reply"] == "The refund was paid."

    with unpack(blob.load()) as files:
        assert token not in files.sessions.read_text(encoding="utf-8")
    assert cli.main(["staff", "reply", "T-0001", "We can help with this."]) == 0
    assert "Reply saved" in capsys.readouterr().out

    with TestClient(api.create_app(**options)) as second:
        tickets = second.get("/api/tickets", headers=headers).json()["tickets"]
        assert tickets[0]["staff_reply"] == "We can help with this."
        assert second.get("/api/staff/overview").json()["refunds"][0]["refund_id"] == "RF-0001"
        follow_up = second.post("/api/chat", headers=headers, json={
            "chat_id": "refund", "message": "Can you confirm?",
        })
        assert follow_up.json()["reply"] == "I remember your earlier message."
        assert any(
            isinstance(message, HumanMessage) and message.content == "Please refund my damaged milk."
            for message in model.seen[-1]
        )
        assert second.post("/api/logout", headers=headers).status_code == 200

    with TestClient(api.create_app(**options)) as third:
        assert third.get("/api/tickets", headers=headers).status_code == 401


def test_X3_blob_conditional_commit_refuses_a_lost_update(blob):
    """Two workers cannot publish changes based on the same initial snapshot."""
    blob.save(Snapshot(b"", None), b"original")
    first = blob.load()
    second = blob.load()
    blob.save(first, b"first")
    with pytest.raises(StateConflict):
        blob.save(second, b"second")
    assert blob.load().body == b"first"


def test_G16_hosted_bad_login_count_is_shared_between_workers(blob):
    """The five failed attempts still lock a customer across cold starts."""
    for _ in range(5):
        with TestClient(api.create_app(require_auth=False)) as client:
            failure = client.post("/api/login", json={"customer_id": "C-101", "last4": "9999"})
            assert failure.status_code == 401
    with TestClient(api.create_app(require_auth=False)) as client:
        locked = client.post("/api/login", json={"customer_id": "C-101", "last4": "4567"})
        assert locked.status_code == 429
