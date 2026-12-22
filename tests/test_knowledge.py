"""Tests for Feature 4, the help center knowledge base (K1-K8).

All tests run offline with `fake_embeddings()` and `memory_qdrant()`; the
real Gemini embeddings and Qdrant Cloud are only used by the evals.
"""
import pytest
from langchain_core.documents import Document

from copilot.knowledge import HelpSearch, build_index, load_help_pages, split_pages
from tests.fakes import fake_embeddings, memory_qdrant

_COLLECTION = "quickbasket_help"


@pytest.fixture
def indexed():
    """Build the real help pages into an in-memory Qdrant with fake embeddings."""
    client = memory_qdrant()
    embeddings = fake_embeddings()
    result = build_index(client, embeddings)
    try:
        yield client, embeddings, result
    finally:
        client.close()


def test_K1_load_help_pages_reads_every_markdown_file():
    """K1: every help page becomes one Document with its file name and title."""
    pages = load_help_pages()

    assert len(pages) == 20
    names = [page.metadata["file"] for page in pages]
    assert names == sorted(names)
    assert "07-refund-policy.md" in names

    refund = next(p for p in pages if p.metadata["file"] == "07-refund-policy.md")
    assert refund.metadata["title"] == "Refund policy"
    assert "How refunds are approved" in refund.page_content
    limits = next(p for p in pages if p.metadata["file"] == "08-refund-time-limits.md")
    assert limits.metadata["title"] == "Refund time limits"
    assert "Fresh items" in limits.page_content


def test_K2_split_pages_at_headings_keeps_source_metadata():
    """K2/K6: chunks follow `## ` sections and remember file, title, heading and source."""
    chunks = split_pages(load_help_pages())

    assert len(chunks) > 20
    for chunk in chunks:
        metadata = chunk.metadata
        assert set(metadata) == {"file", "title", "heading", "source"}
        assert metadata["source"] == f"{metadata['title']} › {metadata['heading']}"
        assert 0 < len(chunk.page_content) <= 800

    fresh = [
        chunk for chunk in chunks
        if chunk.metadata["file"] == "08-refund-time-limits.md"
        and chunk.metadata["heading"] == "Fresh items"
    ]
    assert len(fresh) == 1
    assert fresh[0].metadata["source"] == "Refund time limits › Fresh items"
    assert "within 1 day of delivery" in fresh[0].page_content
    assert "## Grocery and household items" not in fresh[0].page_content


def test_K2_long_section_is_split_with_overlap_and_stays_under_max_chars():
    """K2: a long section becomes several chunks, none above max_chars, with overlap."""
    body = " ".join(
        f"Rule {number}: fresh milk and yogurt can be refunded within one day in Karachi."
        for number in range(1, 30)
    )
    page = Document(
        page_content=f"# Long page\n\n## Refund rules\n{body}\n\n## Short section\nShort body.",
        metadata={"file": "long.md", "title": "Long page"},
    )

    chunks = split_pages([page], max_chars=200)
    long_chunks = [chunk for chunk in chunks if chunk.metadata["heading"] == "Refund rules"]
    short_chunks = [chunk for chunk in chunks if chunk.metadata["heading"] == "Short section"]

    assert len(long_chunks) > 1
    assert all(len(chunk.page_content) <= 200 for chunk in long_chunks)
    assert all(
        chunk.metadata == {
            "file": "long.md",
            "title": "Long page",
            "heading": "Refund rules",
            "source": "Long page › Refund rules",
        }
        for chunk in long_chunks
    )
    # A small overlap means the end of one chunk appears again at the start of the next.
    assert long_chunks[0].page_content[-25:] in long_chunks[1].page_content
    assert len(short_chunks) == 1
    assert short_chunks[0].page_content == "Short body."


def test_K3_K4_build_index_stores_all_chunks_in_named_collection(indexed):
    """K3/K4: build_index stores every chunk with the embedding size in its collection."""
    client, _embeddings, result = indexed
    chunks = split_pages(load_help_pages())

    assert result == {"pages": 20, "chunks": len(chunks)}
    info = client.get_collection(_COLLECTION)
    assert info.config.params.vectors.size == 64
    assert client.count(_COLLECTION).count == len(chunks)


def test_K4_build_index_uses_the_collection_name_it_is_given():
    """K4: the collection name comes from the caller (the QDRANT_COLLECTION setting)."""
    client = memory_qdrant()
    try:
        result = build_index(client, fake_embeddings(), collection="custom_help")

        assert result["pages"] == 20
        assert client.collection_exists("custom_help")
        assert not client.collection_exists(_COLLECTION)
    finally:
        client.close()


def test_K5_rebuild_twice_gives_same_counts_and_no_duplicates():
    """K5: rebuilding deletes and recreates the collection, so nothing is duplicated."""
    client = memory_qdrant()
    embeddings = fake_embeddings()
    try:
        first = build_index(client, embeddings)
        first_count = client.count(_COLLECTION).count
        second = build_index(client, embeddings)
        second_count = client.count(_COLLECTION).count

        assert first == second
        assert first_count == second_count == first["chunks"]
    finally:
        client.close()


def test_K6_search_returns_best_three_chunks_with_source_and_score(indexed):
    """K6: search returns at most 3 chunks, best first, with text, source, file and score."""
    client, embeddings, _result = indexed
    target = next(
        chunk for chunk in split_pages(load_help_pages())
        if chunk.metadata["file"] == "03-delivery-times-and-fees.md"
        and chunk.metadata["heading"] == "Delivery fee"
    )

    result = HelpSearch(client, embeddings).search(target.page_content)

    assert result["found"] is True
    assert result["error"] is None
    results = result["results"]
    assert 1 <= len(results) <= 3
    assert set(results[0]) == {"text", "source", "file", "score"}
    assert results[0]["text"] == target.page_content
    assert results[0]["source"] == "Delivery times and fees › Delivery fee"
    assert results[0]["file"] == "03-delivery-times-and-fees.md"
    assert results[0]["score"] > 0.99
    scores = [item["score"] for item in results]
    assert scores == sorted(scores, reverse=True)


def test_K7_search_below_min_score_is_not_found(indexed):
    """K7: when even the best score is under the cutoff, results are empty and found is False."""
    client, embeddings, _result = indexed
    search = HelpSearch(client, embeddings, min_score=0.6)

    weak = search.search("zorblax quantum spaceship recipe")
    assert weak == {"found": False, "results": [], "error": None}

    exact = split_pages(load_help_pages())[0].page_content
    strict = HelpSearch(client, embeddings, min_score=1.01).search(exact)
    assert strict["found"] is False
    assert strict["results"] == []
    assert strict["error"] is None


def test_K8_search_when_qdrant_is_unreachable_returns_error_not_crash():
    """K8: an unreachable Qdrant gives found False and a clear error, never an exception."""
    class BrokenClient:
        """Qdrant stand-in that fails every call like an offline server."""

        def __getattr__(self, _name):
            def fail(*_args, **_kwargs):
                raise ConnectionError("Qdrant is offline")
            return fail

    result = HelpSearch(BrokenClient(), fake_embeddings()).search("delivery fee")

    assert result["found"] is False
    assert result["results"] == []
    assert isinstance(result["error"], str) and result["error"]


def test_K8_search_on_missing_collection_returns_error_not_crash():
    """K8: searching a collection that was never built reports an error and does not crash."""
    client = memory_qdrant()
    try:
        result = HelpSearch(client, fake_embeddings(), collection="missing_help").search(
            "delivery fee"
        )
    finally:
        client.close()

    assert result["found"] is False
    assert result["results"] == []
    assert isinstance(result["error"], str) and result["error"]


def test_K5_cli_rebuild_index_prints_pages_and_chunks(monkeypatch, capsys):
    """K5: `cli rebuild-index` rebuilds the index and prints the page and chunk counts."""
    import copilot.config as config
    from copilot import cli

    monkeypatch.setattr(config, "get_embeddings", fake_embeddings)
    monkeypatch.setattr(config, "get_vector_client", memory_qdrant)
    monkeypatch.delenv("QDRANT_COLLECTION", raising=False)
    expected_chunks = len(split_pages(load_help_pages()))

    code = cli.main(["rebuild-index"])
    output = capsys.readouterr().out

    assert code == 0
    assert "20 pages" in output
    assert f"{expected_chunks} chunks" in output
    assert "Traceback" not in output


def test_K5_cli_rebuild_index_missing_settings_is_a_clear_error(monkeypatch, capsys):
    """K5/G18: missing embedding settings stop with a clear message, not a traceback."""
    import copilot.config as config
    from copilot import cli

    def missing_key():
        raise RuntimeError("GOOGLE_API_KEY is missing. Add your free key to your .env file.")

    monkeypatch.setattr(config, "get_embeddings", missing_key)

    code = cli.main(["rebuild-index"])
    output = capsys.readouterr().out

    assert code == 1
    assert "GOOGLE_API_KEY" in output
    assert "Traceback" not in output
