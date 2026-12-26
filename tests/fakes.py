"""Fake chat model for tests (TECH-REQUIREMENTS S6).

Tests must never call the real model and never need `.env` (AGENTS.md §9).
`FakeChatModel` returns replies scripted in advance — plain text or a tool
call — records every list of messages it receives, accepts `bind_tools` so it
works inside LangChain's `create_agent`, and can hand out scripted objects for
structured output (used by the ticket triage bonus). It never uses the network.
"""
import json
from math import hypot
from typing import Any
from uuid import uuid4

import httpx
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

from copilot.pinecone_store import PineconeClient


def fake_embeddings() -> DeterministicFakeEmbedding:
    """Return offline embeddings of size 64 for tests (P4, K3).

    The same text always gets the same numbers, so searching the exact text
    of a chunk finds it with a score near 1 and unrelated text scores low.
    """
    return DeterministicFakeEmbedding(size=64)


class MemoryPinecone(PineconeClient):
    """Run the real Pinecone REST client against an in-memory test index."""

    def __init__(self, dimension: int) -> None:
        """Prepare an isolated index with HTTP request capture."""
        self.records: dict[str, dict[str, dict[str, Any]]] = {}
        self.requests: list[httpx.Request] = []
        self.dimension = dimension
        self._failed_path: str | None = None
        self._lsn: dict[str, int] = {}
        super().__init__(
            "quickbasket-help", "test-pinecone-key", transport=httpx.MockTransport(self._respond)
        )

    def fail_next(self, path: str) -> None:
        """Return a 503 for the next request to the given path."""
        self._failed_path = path

    def _respond(self, request: httpx.Request) -> httpx.Response:
        """Check the REST contract and emulate the Pinecone responses used by help search."""
        self.requests.append(request)
        path = request.url.path
        assert request.headers["api-key"] == "test-pinecone-key"
        assert request.headers["x-pinecone-api-version"]
        if self._failed_path == path:
            self._failed_path = None
            return httpx.Response(503, json={"message": "test provider unavailable"})

        if request.url.host == "api.pinecone.io":
            assert (request.method, path) == ("GET", f"/indexes/{self.index_name}")
            return httpx.Response(200, json={
                "host": "test.svc.pinecone.io",
                "dimension": self.dimension,
                "metric": "cosine",
                "status": {"ready": True},
                "spec": {"serverless": {}},
            })

        assert request.url.host == "test.svc.pinecone.io"
        if (request.method, path) == ("GET", "/vectors/fetch"):
            params = request.url.params
            records = self.records.get(params["namespace"], {})
            return httpx.Response(200, json={
                "vectors": {
                    record_id: records[record_id]
                    for record_id in params.get_list("ids") if record_id in records
                }
            })

        assert request.method == "POST"
        payload = json.loads(request.content)
        namespace = payload["namespace"]
        if path == "/vectors/upsert":
            records = payload["vectors"]
            assert all(len(record["values"]) == self.dimension for record in records)
            self.records.setdefault(namespace, {}).update(
                (record["id"], record) for record in records
            )
            lsn = self._lsn.get(namespace, 0) + 1
            self._lsn[namespace] = lsn
            return httpx.Response(
                200, json={"upsertedCount": len(records)},
                headers={"x-pinecone-request-lsn": str(lsn)},
            )

        assert path == "/query"
        assert payload["includeMetadata"] is True
        vector = payload["vector"]
        assert len(vector) == self.dimension
        revision = payload["filter"]["help_revision"]["$eq"]
        matches = []
        for record in self.records.get(namespace, {}).values():
            if record["metadata"].get("help_revision") == revision:
                values = record["values"]
                score = sum(left * right for left, right in zip(vector, values, strict=True))
                score /= hypot(*vector) * hypot(*values)
                matches.append({"id": record["id"], "metadata": record["metadata"], "score": score})
        matches.sort(key=lambda match: match["score"], reverse=True)
        return httpx.Response(
            200, json={"matches": matches[:payload["topK"]]},
            headers={"x-pinecone-max-indexed-lsn": str(self._lsn.get(namespace, 0))},
        )


def memory_pinecone(dimension: int = 64) -> MemoryPinecone:
    """Return a new Pinecone test client that uses no disk or network."""
    return MemoryPinecone(dimension)


def text(content: str) -> AIMessage:
    """Return a scripted plain-text reply (a normal `AIMessage`)."""
    return AIMessage(content=content)


def tool_call(name: str, args: dict[str, Any], call_id: str | None = None) -> AIMessage:
    """Return a scripted reply that asks the agent to run one tool.

    Args:
        name: exact tool name the model should call (e.g. `get_order`).
        args: the tool inputs (e.g. `{"order_id": "QB-1001"}`).
        call_id: optional id for matching the result; a unique one is made
            when omitted so several calls in one run never collide.
    """
    return AIMessage(
        content="",
        tool_calls=[{
            "name": name,
            "args": dict(args),
            "id": call_id or f"call_{uuid4().hex[:8]}",
            "type": "tool_call",
        }],
    )


def multi_tool_call(*calls: tuple[str, dict[str, Any]]) -> AIMessage:
    """Return a scripted reply that asks the agent to run several tools (S6, G8).

    Args:
        *calls: `(name, args)` pairs in the order the model requests them.
            Each call gets its own unique id so the results match up.
    """
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": name,
                "args": dict(args),
                "id": f"call_{uuid4().hex[:8]}",
                "type": "tool_call",
            }
            for name, args in calls
        ],
    )


class FakeChatModel(BaseChatModel):
    """Chat model that plays back scripted replies without any network call.

    `replies` is a list of `AIMessage` (use `text(...)` / `tool_call(...)`) or
    plain strings or exceptions; one item is consumed per model call, in order.
    Every call is recorded in `seen` (a list of message lists) so tests can inspect the
    exact instructions and history the model received. `bound_tools` records
    the tool names `create_agent` bound through `bind_tools`.
    """

    replies: list[Any] = []
    structured_replies: list[Any] = []
    seen: list[list[BaseMessage]] = []
    bound_tools: list[str] = []

    def __init__(self, replies: list[Any] | None = None, *,
                 structured: list[Any] | None = None, **kwargs: Any) -> None:
        """Allow `FakeChatModel([...])` plus keyword overrides."""
        super().__init__(
            replies=list(replies or []),
            structured_replies=list(structured or []),
            **kwargs,
        )

    @property
    def _llm_type(self) -> str:
        """LangChain identifier for this fake model."""
        return "fake-scripted"

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None,
                  run_manager: Any = None, **kwargs: Any) -> ChatResult:
        """Record the messages seen, then hand back the next scripted reply."""
        self.seen.append(list(messages))
        if not self.replies:
            raise RuntimeError("FakeChatModel has no scripted reply left")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            reply = AIMessage(content=reply)
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeChatModel":
        """Accept the agent's tool list (S6) and remember the tool names."""
        self.bound_tools = [getattr(tool, "name", str(tool)) for tool in tools]
        return self

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        """Return a runnable handing out the next scripted structured object.

        A scripted `dict` is turned into `schema(**dict)`; an already-built
        object is returned as is. Used by the triage bonus (`TicketTriage`).
        """
        model = self

        def _next(_input: Any) -> Any:
            if not model.structured_replies:
                raise RuntimeError(
                    "FakeChatModel has no scripted structured reply left"
                )
            reply = model.structured_replies.pop(0)
            if isinstance(reply, dict):
                return schema(**reply)
            return reply

        return RunnableLambda(_next)
