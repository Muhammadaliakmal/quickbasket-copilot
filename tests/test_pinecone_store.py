"""Exercise the Pinecone wire protocol without Gemini or a network connection."""

import json
from contextlib import closing

import httpx
import pytest

from copilot.pinecone_store import PineconeClient

_HOST = "help-index.svc.example.pinecone.io"
_INDEX = {
    "host": _HOST,
    "metric": "cosine",
    "dimension": 2,
    "status": {"ready": True},
    "spec": {"serverless": {}},
}


def test_K5_waits_for_pinecone_to_index_the_last_write(monkeypatch):
    """Pinecone can accept an upsert before queries reflect its records."""
    from copilot import pinecone_store

    monkeypatch.setattr(pinecone_store, "sleep", lambda _seconds: None)
    calls = []
    indexed_lsn = iter(["6", "7"])
    record = {
        "id": "chunk-0",
        "values": [1.0, 0.0],
        "metadata": {"text": "Delivery help", "help_revision": "revision-1"},
    }
    match = {"id": record["id"], "score": 1.0, "metadata": record["metadata"]}

    def respond(request):
        calls.append(request.url.path)
        assert request.headers["Api-Key"] == "test-key"
        assert request.headers["X-Pinecone-Api-Version"] == "2025-10"
        if request.url.host == "api.pinecone.io":
            assert request.method == "GET"
            assert request.url.path == "/indexes/help-index"
            return httpx.Response(200, json=_INDEX)
        assert request.url.host == _HOST
        assert request.method == "POST"
        body = json.loads(request.content)
        if request.url.path == "/vectors/upsert":
            assert body == {"namespace": "help", "vectors": [record]}
            return httpx.Response(200, json={"upsertedCount": 1},
                                  headers={"x-pinecone-request-lsn": "7"})
        assert request.url.path == "/query"
        assert body == {
            "namespace": "help",
            "vector": record["values"],
            "topK": 3,
            "includeMetadata": True,
            "filter": {"help_revision": {"$eq": "revision-1"}},
        }
        lsn = next(indexed_lsn)
        return httpx.Response(200, json={"matches": [match] if lsn == "7" else []},
                              headers={"x-pinecone-max-indexed-lsn": lsn})

    transport = httpx.MockTransport(respond)
    with closing(PineconeClient("help-index", "test-key", transport=transport)) as client:
        last_lsn = client.upsert("help", [record])
        assert client.query("help", record["values"], "revision-1", 3,
                            minimum_lsn=last_lsn) == [match]
    assert calls == ["/indexes/help-index", "/vectors/upsert", "/query", "/query"]


def test_K4_rejects_wrong_index_dimension_before_the_query():
    """An index with a different dimension must never receive the query vector."""
    def respond(request):
        assert request.url.host == "api.pinecone.io"
        return httpx.Response(200, json=_INDEX)

    with closing(PineconeClient("help-index", "test-key",
                                transport=httpx.MockTransport(respond))) as client:
        with pytest.raises(RuntimeError, match=r"dimension is 2.*embedding has 3"):
            client.query("help", [1.0, 0.0, 0.0], "revision-1", 3)


def test_G18_pinecone_response_body_stays_out_of_errors():
    """Provider error details must never surface in CLI output or customer chat."""
    def respond(request):
        return httpx.Response(403, json={"message": request.headers["Api-Key"]})

    with closing(PineconeClient("help-index", "test-secret",
                                transport=httpx.MockTransport(respond))) as client:
        with pytest.raises(RuntimeError, match="Pinecone returned HTTP 403") as error:
            client.check_dimension(2)
    assert "test-secret" not in str(error.value)
