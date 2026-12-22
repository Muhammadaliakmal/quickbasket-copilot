"""Tests for Feature 4, the help center knowledge base (K1-K8).

All tests run offline with `fake_embeddings()` and `memory_pinecone()`; the
real Gemini embeddings and Pinecone Cloud are only used by the evals.
"""
import pytest
from langchain_core.documents import Document

from copilot.knowledge import HelpSearch, build_index, load_help_pages, split_pages
from tests.fakes import fake_embeddings, memory_pinecone

_NAMESPACE = "quickbasket_help"
_ACTIVE_RECORD = "quickbasket-help-active"


@pytest.fixture
def indexed():
    """Build the real help pages into an Pinecone HTTP fake with fake embeddings."""
    client = memory_pinecone()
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


def test_K3_K4_build_index_stores_all_chunks_in_named_namespace(indexed):
    """K3/K4: every help chunk is upserted with a vector and source metadata."""
    client, embeddings, result = indexed
    chunks = split_pages(load_help_pages())

    assert result == {"pages": 20, "chunks": len(chunks)}
    records = client.records[_NAMESPACE]
    revision = records[_ACTIVE_RECORD]["metadata"]["active_revision"]
    stored = [record for record_id, record in records.items() if record_id != _ACTIVE_RECORD]
    assert len(stored) == len(chunks)
    for chunk, record in zip(chunks, stored, strict=True):
        assert len(record["values"]) == 64
        assert record["values"] == embeddings.embed_query(chunk.page_content)
        assert record["metadata"] == {
            **chunk.metadata, "text": chunk.page_content, "help_revision": revision,
        }


def test_K4_build_index_uses_the_namespace_it_is_given(indexed):
    """K4: searches in different namespaces see only their own help articles."""
    client, embeddings, _result = indexed
    custom = "custom_help"
    result = build_index(client, embeddings, collection=custom)

    assert result["pages"] == 20
    assert set(client.records) == {_NAMESPACE, custom}
    target = split_pages(load_help_pages())[0].page_content
    found = HelpSearch(client, embeddings, collection=custom).search(target)
    assert found["results"][0]["text"] == target


def test_K5_rebuild_twice_gives_same_counts_and_no_duplicates(indexed):
    """K5: rebuilding the same corpus leaves record IDs and counts stable."""
    client, embeddings, first = indexed
    first_ids = set(client.records[_NAMESPACE])
    second = build_index(client, embeddings)

    assert first == second
    assert len(first_ids) == first["chunks"] + 1
    assert set(client.records[_NAMESPACE]) == first_ids


def test_K5_failed_multi_batch_rebuild_preserves_the_published_articles(
    tmp_path, monkeypatch
):
    """K5: partial uploads stay hidden, and a retry publishes only the new revision."""
    original = "Orders placed before noon ship the same day."
    replacement = "Pickup orders are ready after the confirmation text."
    page = tmp_path / "delivery.md"
    page.write_text(f"# Delivery\n\n## Dispatch\n{original}", encoding="utf-8")
    client = memory_pinecone()
    embeddings = fake_embeddings()
    search = HelpSearch(client, embeddings, min_score=0.99)
    try:
        build_index(client, embeddings, folder=tmp_path)
        original_marker = client.records[_NAMESPACE][_ACTIVE_RECORD]["metadata"].copy()
        sections = [f"## Pickup\n{replacement}"] + [
            f"## Pickup rule {index}\nPick up at counter {index}."
            for index in range(70)
        ]
        page.write_text("# Pickup\n\n" + "\n\n".join(sections), encoding="utf-8")
        upsert = client.upsert
        attempts = 0

        def fail_after_first_batch(namespace, records):
            nonlocal attempts
            attempts += 1
            if attempts == 2:
                client.fail_next("/vectors/upsert")
            return upsert(namespace, records)

        with monkeypatch.context() as patch:
            patch.setattr(client, "upsert", fail_after_first_batch)
            with pytest.raises(RuntimeError, match="503"):
                build_index(client, embeddings, folder=tmp_path)

        assert attempts == 2
        assert client.records[_NAMESPACE][_ACTIVE_RECORD]["metadata"] == original_marker
        assert search.search(original)["results"][0]["text"] == original
        assert search.search(replacement) == {"found": False, "results": [], "error": None}

        assert build_index(client, embeddings, folder=tmp_path) == {"pages": 1, "chunks": 71}
        assert search.search(replacement)["results"][0]["text"] == replacement
        assert search.search(original) == {"found": False, "results": [], "error": None}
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


def test_K8_search_when_pinecone_is_unreachable_returns_error_not_crash():
    """K8: an unreachable Pinecone gives found False and a clear error, never an exception."""
    client = memory_pinecone()
    client.fail_next("/indexes/quickbasket-help")
    try:
        result = HelpSearch(client, fake_embeddings()).search("delivery fee")
    finally:
        client.close()

    assert result["found"] is False
    assert result["results"] == []
    assert isinstance(result["error"], str) and result["error"]


def test_K8_search_on_unbuilt_namespace_returns_error_not_crash():
    """K8: searching a namespace that was never built reports an error and does not crash."""
    client = memory_pinecone()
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
    client = memory_pinecone()
    monkeypatch.setattr(config, "get_vector_client", lambda: client)
    monkeypatch.setenv("PINECONE_NAMESPACE", "cli_help")
    expected_chunks = len(split_pages(load_help_pages()))

    code = cli.main(["rebuild-index"])
    output = capsys.readouterr().out

    assert code == 0
    assert "20 pages" in output
    assert f"{expected_chunks} chunks" in output
    assert set(client.records) == {"cli_help"}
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
