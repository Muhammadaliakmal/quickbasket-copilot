"""Setup tests (TECH-REQUIREMENTS S7): data files load and settings come from the environment.

These tests never touch the network and never need a real API key.
"""
import json
import sys
from pathlib import Path

import pytest

# Project root: one level above tests/ (works no matter where pytest is started from)
ROOT = Path(__file__).resolve().parent.parent


def test_setup_data_loads_25_orders_20_products():
    """S7: the given data files load and hold exactly 25 orders and 20 products."""
    orders = json.loads((ROOT / "data" / "orders.json").read_text(encoding="utf-8"))
    products = json.loads((ROOT / "data" / "products.json").read_text(encoding="utf-8"))

    assert len(orders) == 25
    assert len(products) == 20
    # Every order must have the fields the store returns (R2)
    for order in orders:
        assert "order_id" in order and "items" in order and "status" in order


def test_setup_settings_come_from_env(monkeypatch):
    """S7: settings are read from the environment, never hardcoded (R29)."""
    from copilot.config import store_today

    # Simulate a different machine's .env value
    monkeypatch.setenv("STORE_TODAY", "2026-01-02")
    assert store_today() == "2026-01-02"


def test_setup_missing_store_today_fails_clearly(monkeypatch):
    """S7: a missing STORE_TODAY is a clear error naming the setting —
    never a guessed date that could decide a refund wrongly (R11, R29)."""
    from copilot.config import store_today

    monkeypatch.delenv("STORE_TODAY", raising=False)
    with pytest.raises(RuntimeError, match="STORE_TODAY"):
        store_today()


def test_setup_fake_model_calls_one_tool_in_agent():
    """S6/S7: the fake model scripts a tool call, `create_agent` runs the tool,
    the result comes back to the model and the final reply is returned — all
    offline, with no key and no network."""
    from langchain.agents import create_agent
    from langchain_core.tools import tool

    from tests.fakes import FakeChatModel, text, tool_call

    @tool
    def double(number: int) -> str:
        """Return twice the number."""
        return str(number * 2)

    model = FakeChatModel([
        tool_call("double", {"number": 21}),
        text("The answer is 42."),
    ])
    agent = create_agent(model, tools=[double])
    result = agent.invoke({"messages": [{"role": "user", "content": "Double 21"}]})

    # The tool really ran and its result went back to the model.
    tool_messages = [m for m in result["messages"] if m.type == "tool"]
    assert tool_messages and tool_messages[0].content == "42"
    assert result["messages"][-1].content == "The answer is 42."
    # The fake recorded both model calls and accepted the bound tool list.
    assert len(model.seen) == 2
    assert model.bound_tools == ["double"]


def _set_model_env(monkeypatch, **overrides):
    """Set a valid offline settings environment for get_model() tests."""
    values = {
        "GOOGLE_API_KEY": "test-dummy-key",
        "MODEL": "google_genai:gemini-3.1-flash-lite",
        "REQUESTS_PER_MINUTE": "6",
    }
    values.update(overrides)
    for name, value in values.items():
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)


def test_S4_model_built_from_settings(monkeypatch):
    """S4/R29: the model comes from MODEL and the key from GOOGLE_API_KEY, with
    retries, a rate limiter sized from REQUESTS_PER_MINUTE, and NO temperature
    set (Google advises Gemini 3's default). Construction is offline."""
    from langchain_core.language_models import BaseChatModel
    from langchain_core.rate_limiters import InMemoryRateLimiter

    from copilot.config import get_model

    _set_model_env(monkeypatch)
    model = get_model()

    assert isinstance(model, BaseChatModel)
    assert model.model == "gemini-3.1-flash-lite"   # from MODEL, after the provider prefix
    assert model.max_retries >= 1                    # a few retries (S4)
    assert isinstance(model.rate_limiter, InMemoryRateLimiter)
    assert model.temperature is None                 # S4: do not set temperature

    # REQUESTS_PER_MINUTE missing falls back to 6.
    _set_model_env(monkeypatch, REQUESTS_PER_MINUTE=None)
    assert get_model().rate_limiter is not None


def test_S4_missing_key_or_model_stops_clearly(monkeypatch):
    """S4/R29: a missing key, a missing model name or a bad
    REQUESTS_PER_MINUTE stops with a clear error naming the setting."""
    from copilot.config import get_model

    _set_model_env(monkeypatch, GOOGLE_API_KEY=None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GOOGLE_API_KEY"):
        get_model()

    _set_model_env(monkeypatch, MODEL=None)
    with pytest.raises(RuntimeError, match="MODEL"):
        get_model()

    _set_model_env(monkeypatch, REQUESTS_PER_MINUTE="lots")
    with pytest.raises(RuntimeError, match="REQUESTS_PER_MINUTE"):
        get_model()

    _set_model_env(monkeypatch, REQUESTS_PER_MINUTE="0")
    with pytest.raises(RuntimeError, match="REQUESTS_PER_MINUTE"):
        get_model()


def test_S4_config_module_runs_real_check(monkeypatch, capsys):
    """S5: `python -m copilot.config` calls the model once and prints the
    reply; with a missing setting it prints the clear error and exits
    non-zero instead of a traceback."""
    import runpy

    # Never read the local .env here: it may hold a real key, and tests must
    # never call the real model (AGENTS.md section 9).
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    _set_model_env(monkeypatch, GOOGLE_API_KEY="")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    # Simulate a fresh `python -m` invocation after other tests import config.
    monkeypatch.delitem(sys.modules, "copilot.config", raising=False)
    with pytest.raises(SystemExit) as stopped:
        runpy.run_module("copilot.config", run_name="__main__")
    assert stopped.value.code != 0
    captured = capsys.readouterr()
    assert "GOOGLE_API_KEY" in (captured.out + captured.err)
    assert "Traceback" not in (captured.out + captured.err)


def test_S5_reply_text_joins_content_blocks():
    """S5: the config check prints readable text even when Gemini returns blocks."""
    from copilot.config import _reply_text

    assert _reply_text("Hello") == "Hello"
    blocks = [{"type": "text", "text": "Hello"}, {"type": "text", "text": "team"}]
    assert _reply_text(blocks) == "Hello team"


def _set_rag_env(monkeypatch, **overrides):
    """Set a valid offline Phase 2 settings environment for embedding tests."""
    values = {
        "GOOGLE_API_KEY": "test-dummy-key",
        "EMBEDDING_MODEL": "gemini-embedding-001",
        "EMBEDDING_DIM": "768",
        "PINECONE_API_KEY": "test-pinecone-key",
        "PINECONE_INDEX": "",
        "PINECONE_NAMESPACE": "",
    }
    values.update(overrides)
    for name, value in values.items():
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)


def test_P3_get_embeddings_builds_gemini_model_from_settings(monkeypatch):
    """P3/K3: get_embeddings reads EMBEDDING_MODEL/EMBEDDING_DIM from the
    environment, sets output_dimensionality, and never sets task_type."""
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    from copilot.config import get_embeddings

    _set_rag_env(monkeypatch, EMBEDDING_DIM="384")
    embeddings = get_embeddings()

    assert isinstance(embeddings, GoogleGenerativeAIEmbeddings)
    assert embeddings.model == "gemini-embedding-001"
    assert embeddings.output_dimensionality == 384
    assert embeddings.task_type is None


def test_P3_get_embeddings_missing_settings_stop_clearly(monkeypatch):
    """P3/G18: a missing key, model name or bad dimension names the setting."""
    from copilot.config import get_embeddings

    _set_rag_env(monkeypatch, EMBEDDING_MODEL=None)
    with pytest.raises(RuntimeError, match="EMBEDDING_MODEL"):
        get_embeddings()

    _set_rag_env(monkeypatch, GOOGLE_API_KEY=None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GOOGLE_API_KEY"):
        get_embeddings()

    _set_rag_env(monkeypatch, EMBEDDING_DIM="many")
    with pytest.raises(RuntimeError, match="EMBEDDING_DIM"):
        get_embeddings()

    _set_rag_env(monkeypatch, EMBEDDING_DIM="0")
    with pytest.raises(RuntimeError, match="EMBEDDING_DIM"):
        get_embeddings()


@pytest.mark.parametrize("api_key", [None, "   "])
def test_P3_get_vector_client_requires_api_key(monkeypatch, api_key):
    """P3/K4: missing and whitespace-only Pinecone keys fail during setup."""
    from copilot.config import get_vector_client

    _set_rag_env(monkeypatch, PINECONE_API_KEY=api_key)
    with pytest.raises(RuntimeError, match="PINECONE_API_KEY"):
        get_vector_client()


def test_P3_get_vector_client_uses_index_and_key_without_network(monkeypatch):
    """P3/K4/G18: settings are trimmed and passed to the lazy backend client."""
    import copilot.config as config

    calls = []

    def recorder(**kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(config, "PineconeClient", recorder)
    _set_rag_env(
        monkeypatch,
        PINECONE_INDEX="  configured-help  ",
        PINECONE_API_KEY="  test-pinecone-key  ",
        PINECONE_NAMESPACE="  configured_namespace  ",
    )
    config.get_vector_client()

    assert calls == [{"index_name": "configured-help", "api_key": "test-pinecone-key"}]
    assert config.get_help_namespace() == "configured_namespace"


def test_P3_get_vector_client_defaults_and_index_validation(monkeypatch):
    """P3/K4: fallback names match the example and invalid names fail locally."""
    from copilot.config import get_help_namespace, get_vector_client

    _set_rag_env(monkeypatch)
    client = get_vector_client()
    try:
        assert client.index_name == "quickbasket-help"
        assert get_help_namespace() == "quickbasket_help"
    finally:
        client.close()

    _set_rag_env(monkeypatch, PINECONE_INDEX="not/a-valid-index")
    with pytest.raises(RuntimeError, match="PINECONE_INDEX"):
        get_vector_client()


def test_P4_fake_embeddings_are_deterministic_size_64():
    """P4: fake_embeddings returns 64-number vectors, equal for equal text only."""
    from langchain_core.embeddings import DeterministicFakeEmbedding

    from tests.fakes import fake_embeddings

    embeddings = fake_embeddings()
    assert isinstance(embeddings, DeterministicFakeEmbedding)
    assert embeddings.size == 64

    first = embeddings.embed_query("Refund policy")
    assert len(first) == 64
    assert first == embeddings.embed_query("Refund policy")
    assert first != embeddings.embed_query("Delivery areas")


def test_P4_memory_pinecone_uses_control_plane_and_validates_dimension_offline():
    """P4: the real adapter validates the mocked index and caches its description."""
    from tests.fakes import memory_pinecone

    client = memory_pinecone(dimension=64)
    try:
        assert not client.requests
        client.check_dimension(64)
        with pytest.raises(RuntimeError, match=r"dimension is 64.*embedding has 128"):
            client.check_dimension(128)
        request, = client.requests
        assert request.method == "GET"
        assert str(request.url) == "https://api.pinecone.io/indexes/quickbasket-help"
        assert request.headers["Api-Key"] == "test-pinecone-key"
        assert request.headers["X-Pinecone-Api-Version"]
    finally:
        client.close()


@pytest.mark.parametrize(
    ("index_changes", "message"),
    [
        ({"metric": "dotproduct"}, "cosine similarity"),
        ({"spec": {"pod": {}}}, "serverless index"),
        ({"status": {"ready": False}}, "not ready"),
        ({"host": "pinecone.io.example.com"}, "invalid index hostname"),
    ],
)
def test_P3_pinecone_index_metadata_must_match_supported_search(index_changes, message):
    """P3/K4/G18: reject unsupported index metadata before querying its host."""
    import httpx

    from copilot.pinecone_store import PineconeClient

    def describe_index(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.pinecone.io"
        return httpx.Response(200, json={
            "host": "test.svc.pinecone.io",
            "dimension": 64,
            "metric": "cosine",
            "spec": {"serverless": {}},
            "status": {"ready": True},
            **index_changes,
        })

    client = PineconeClient(
        "quickbasket-help", "test-pinecone-key", transport=httpx.MockTransport(describe_index)
    )
    try:
        with pytest.raises(RuntimeError, match=message):
            client.check_dimension(64)
    finally:
        client.close()


def test_P3_rag_check_prints_embedding_length_and_pinecone_ok(monkeypatch, capsys):
    """P3: the rag check prints the vector length and verifies the Pinecone index."""
    import copilot.config as config
    from tests.fakes import fake_embeddings, memory_pinecone

    monkeypatch.setattr(config, "get_embeddings", fake_embeddings)
    monkeypatch.setattr(config, "get_vector_client", memory_pinecone)
    config._check_rag()

    output = capsys.readouterr().out
    assert "Embedding length: 64" in output
    assert "Pinecone OK" in output
