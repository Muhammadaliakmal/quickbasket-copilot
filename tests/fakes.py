"""Fake chat model for tests (TECH-REQUIREMENTS S6).

Tests must never call the real model and never need `.env` (AGENTS.md §9).
`FakeChatModel` returns replies scripted in advance — plain text or a tool
call — records every list of messages it receives, accepts `bind_tools` so it
works inside LangChain's `create_agent`, and can hand out scripted objects for
structured output (used by the ticket triage bonus). It never uses the network.
"""
from typing import Any
from uuid import uuid4

from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from qdrant_client import QdrantClient


def fake_embeddings() -> DeterministicFakeEmbedding:
    """Return offline embeddings of size 64 for tests (P4, K3).

    The same text always gets the same numbers, so searching the exact text
    of a chunk finds it with a score near 1 and unrelated text scores low.
    """
    return DeterministicFakeEmbedding(size=64)


def memory_qdrant() -> QdrantClient:
    """Return an in-memory Qdrant client; tests never touch disk or cloud (P4, K4)."""
    return QdrantClient(":memory:")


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
    plain strings; one item is consumed per model call, in order. Every call
    is recorded in `seen` (a list of message lists) so tests can inspect the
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
