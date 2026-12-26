"""Project settings (TECH-REQUIREMENTS S4-S5, Phase 2 P3).

Everything comes from the environment (.env). This module is the ONLY place
allowed to create a chat model, an embedding model or a Pinecone client; every
other module receives them from outside, so tests can pass fakes
(R29, G18, contract section 4).
"""
import os
import sys

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.embeddings import Embeddings
from langchain_core.messages import HumanMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from copilot.pinecone_store import PineconeClient

# Read .env into the environment once, at import.
# load_dotenv never overwrites variables already set, so tests can monkeypatch.
load_dotenv()

# S4: a few retries for short network hiccups. The temperature is never set:
# Google advises keeping Gemini 3 models at their default (1.0).
_MAX_RETRIES = 3
# R28: bound each provider request so a stalled connection can recover.
_MODEL_TIMEOUT_SECONDS = 20
# S4: REQUESTS_PER_MINUTE falls back to 6 when missing or blank.
_DEFAULT_REQUESTS_PER_MINUTE = "6"


def store_today() -> str:
    """Return the store's date as text, like "2026-12-21" (STORE_TODAY setting).

    The project fixes today at 21 December 2026 (CLIENT-BRIEF); the real
    system date is never used in business logic (R11 refund day counting).

    Raises:
        RuntimeError: if STORE_TODAY is missing or empty — better a clear
            stop than a wrong refund decision later.
    """
    today = os.getenv("STORE_TODAY", "").strip()
    if not today:
        raise RuntimeError(
            "STORE_TODAY is missing. Add STORE_TODAY=2026-12-21 to your .env file."
        )
    return today


def _requests_per_minute() -> float:
    """Read REQUESTS_PER_MINUTE and turn it into requests per second (S4).

    Missing or blank falls back to 6. Anything that
    is not a positive whole number stops with a clear error naming the
    setting, so a typo never silently hammers the free-tier limit.
    """
    raw = os.getenv("REQUESTS_PER_MINUTE", "").strip() or _DEFAULT_REQUESTS_PER_MINUTE
    try:
        rpm = int(raw)
    except ValueError:
        rpm = 0
    if rpm <= 0:
        raise RuntimeError(
            f"REQUESTS_PER_MINUTE must be a positive whole number (got {raw!r})."
        )
    return rpm / 60.0


def get_model():
    """Create the chat model named in MODEL, with retries and a rate limiter (S4, R29).

    Reads three settings from the environment (never hardcoded, R29):
    `GOOGLE_API_KEY`, `MODEL` (like `google_genai:gemini-3.1-flash-lite`) and
    `REQUESTS_PER_MINUTE`. No temperature is passed on purpose: Google advises
    keeping Gemini 3 models at their default (S4).

    Returns:
        A ready LangChain chat model; constructing it makes no network call.

    Raises:
        RuntimeError: when the key or the model name is missing, or the rate
            setting is not a positive whole number — always naming the setting.
    """
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is missing. Add your free key from Google AI Studio "
            "to your .env file."
        )
    model_name = os.getenv("MODEL", "").strip()
    if not model_name:
        raise RuntimeError(
            "MODEL is missing. Add MODEL=google_genai:gemini-3.1-flash-lite "
            "to your .env file."
        )
    # S4: keep under the free-tier limit — one shared bucket, no bursts.
    limiter = InMemoryRateLimiter(
        requests_per_second=_requests_per_minute(),
        check_every_n_seconds=0.1,
        max_bucket_size=1,
    )
    # S4: no temperature argument here on purpose (Gemini 3 default is advised).
    return init_chat_model(
        model_name,
        api_key=api_key,
        max_retries=_MAX_RETRIES,
        timeout=_MODEL_TIMEOUT_SECONDS,
        rate_limiter=limiter,
    )


def _embedding_dim() -> int:
    """Read EMBEDDING_DIM as a positive whole number (P3, K3).

    Missing or invalid values stop with a clear error naming the setting, so
    a typo never creates an index with the wrong vector size.
    """
    raw = os.getenv("EMBEDDING_DIM", "").strip()
    try:
        dim = int(raw)
    except ValueError:
        dim = 0
    if dim <= 0:
        raise RuntimeError(
            "EMBEDDING_DIM must be a positive whole number "
            f"(got {raw!r}). Add EMBEDDING_DIM=768 to your .env file."
        )
    return dim


class _FastEmbedEmbeddings(Embeddings):
    """LangChain wrapper around fastembed's TextEmbedding (backup only, P3).

    `fastembed` is not installed by default. It is imported lazily so the
    normal Gemini path works without it; a lead must approve adding the
    package before the backup model can be used.
    """

    def __init__(self, model_name: str) -> None:
        """Load the FastEmbed model named after the `fastembed:` prefix."""
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise RuntimeError(
                "EMBEDDING_MODEL uses fastembed, but the fastembed package is "
                "not installed. Ask your lead before adding it: uv add fastembed"
            ) from exc
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed help chunks; fastembed yields numpy arrays, the API wants lists."""
        return [vector.tolist() for vector in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        """Embed one search question with fastembed's query prefix."""
        return next(iter(self._model.query_embed(text))).tolist()


def get_embeddings() -> Embeddings:
    """Create the embedding model named in EMBEDDING_MODEL (P3, K3, G18).

    `gemini-embedding-001` uses `GoogleGenerativeAIEmbeddings` with
    `output_dimensionality=EMBEDDING_DIM`. `task_type` is never set: LangChain
    already marks help pages as documents and search questions as queries.
    A model name starting with `fastembed:` selects the backup adapter.

    Returns:
        A LangChain `Embeddings` object; constructing it makes no network call.

    Raises:
        RuntimeError: when a required setting is missing or invalid.
    """
    model_name = os.getenv("EMBEDDING_MODEL", "").strip()
    if not model_name:
        raise RuntimeError(
            "EMBEDDING_MODEL is missing. Add EMBEDDING_MODEL=gemini-embedding-001 "
            "to your .env file."
        )
    dim = _embedding_dim()
    if model_name.startswith("fastembed:"):
        return _FastEmbedEmbeddings(model_name.removeprefix("fastembed:"))
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is missing. Add your free key from Google AI Studio "
            "to your .env file."
        )
    # K3: never pass task_type; LangChain marks documents and queries correctly.
    return GoogleGenerativeAIEmbeddings(
        model=model_name,
        google_api_key=api_key,
        output_dimensionality=dim,
    )


def get_vector_client() -> PineconeClient:
    """Configure the backend Pinecone client from its index name and secret key."""
    api_key = os.getenv("PINECONE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("PINECONE_API_KEY is missing. Set it in the backend environment.")
    index_name = os.getenv("PINECONE_INDEX", "").strip() or "quickbasket-help"
    return PineconeClient(index_name=index_name, api_key=api_key)


def get_help_namespace() -> str:
    """Return the Pinecone namespace shared by indexing and help search."""
    from copilot.knowledge import DEFAULT_HELP_NAMESPACE

    return os.getenv("PINECONE_NAMESPACE", "").strip() or DEFAULT_HELP_NAMESPACE


def _reply_text(content: object) -> str:
    """Return the readable text of a model reply, joining content blocks (S5)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block if isinstance(block, str) else block.get("text", "")
            for block in content
            if isinstance(block, str) or isinstance(block, dict)
        ]
        return " ".join(str(part) for part in parts if part)
    return str(content)


def _check_model() -> None:
    """S5: make one real call to the model and print its reply."""
    model = get_model()
    reply = model.invoke([
        HumanMessage(content="Reply with a short hello to the QuickBasket support team.")
    ])
    print(_reply_text(reply.content))


def _check_rag() -> None:
    """P3: embed one short text and ping Pinecone, printing both checks."""
    vector = get_embeddings().embed_query("QuickBasket help center check")
    print(f"Embedding length: {len(vector)}")
    client = get_vector_client()
    try:
        client.check_dimension(len(vector))
    finally:
        client.close()
    print("Pinecone OK")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "model"
    try:
        if command == "rag":
            _check_rag()
        else:
            _check_model()
    except Exception as exc:
        print(f"Configuration error: {exc}")
        raise SystemExit(1)
