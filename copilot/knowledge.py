"""Help center knowledge base (Feature 4: K1-K8).

Loads the help center Markdown pages, splits them into section-sized chunks,
stores their embeddings in Pinecone and searches them for the customer
assistant. The embedding model and Pinecone client are always passed in from
`copilot.config`, so tests can use the offline fakes (G18).
"""
import json
import re
from hashlib import sha256
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from copilot.pinecone_store import PineconeClient

# K2: a little overlap keeps a sentence split across two chunks searchable.
_MAX_CHUNK_OVERLAP = 100
# K6: the search returns at most this many chunks, best first.
_MAX_RESULTS = 3
# K7: used when the caller does not pass a cutoff.
_DEFAULT_MIN_SCORE = 0.6
# K4: keep help data isolated from other users of the index.
DEFAULT_HELP_NAMESPACE = "quickbasket_help"
_ACTIVE_REVISION_ID = "quickbasket-help-active"
# Leave room under Pinecone's 2 MB limit for full-size Gemini vectors.
_UPSERT_BATCH_SIZE = 16

_TITLE_LINE = re.compile(r"^#[ \t]+(.+?)[ \t]*$", re.MULTILINE)
_HEADING_LINE = re.compile(r"^##[ \t]+(.+?)[ \t]*$", re.MULTILINE)
_PREAMBLE_TITLE_LINE = re.compile(r"^#[ \t]+.*$", re.MULTILINE)


def load_help_pages(folder: str | Path = "data/help") -> list[Document]:
    """Load every help center Markdown page as one LangChain document (K1).

    Pages are read in filename order so the index is built the same way every
    time. Each document keeps the whole Markdown text and remembers its file
    name (like `07-refund-policy.md`) and its `# ` title.

    Args:
        folder: folder holding the help center `.md` files.

    Returns:
        One `Document` per `.md` file, sorted by file name.
    """
    pages: list[Document] = []
    for path in sorted(Path(folder).glob("*.md")):
        text = path.read_text(encoding="utf-8").strip()
        match = _TITLE_LINE.search(text)
        # Fall back to the file name if a page has no top-level heading.
        title = match.group(1).strip() if match else path.stem
        pages.append(Document(
            page_content=text,
            metadata={"file": path.name, "title": title},
        ))
    return pages


def _sections(page: Document) -> list[tuple[str, str]]:
    """Split one page into `(heading, body)` pairs at `## ` lines (K2).

    The page title before the first `## ` is dropped because it is already in
    the metadata. Text before the first heading that is not the title is kept
    as a section under the page title.
    """
    text = page.page_content.replace("\r\n", "\n").strip()
    title = str(page.metadata.get("title", "")).strip()
    matches = list(_HEADING_LINE.finditer(text))

    if not matches:
        body = _PREAMBLE_TITLE_LINE.sub("", text, count=1).strip()
        return [(title, body)] if body else []

    sections: list[tuple[str, str]] = []
    preamble = _PREAMBLE_TITLE_LINE.sub("", text[:matches[0].start()], count=1).strip()
    if preamble:
        sections.append((title, preamble))

    for index, match in enumerate(matches):
        heading = match.group(1).strip()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[match.end():end].strip()
        if body:
            sections.append((heading, body))
    return sections


def split_pages(pages: list[Document], max_chars: int = 800) -> list[Document]:
    """Split pages at `## ` headings, then by size with overlap (K2).

    Each section becomes one or more chunks. A section longer than `max_chars`
    is split again by `RecursiveCharacterTextSplitter` with a small overlap,
    so no chunk is longer than `max_chars`. Every chunk keeps `file`, `title`,
    `heading` and `source` (`"Title › Heading"`) in its metadata.

    Args:
        pages: documents from `load_help_pages`.
        max_chars: largest allowed chunk length in characters.

    Returns:
        All chunks in page and section order.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be a positive whole number.")
    overlap = min(_MAX_CHUNK_OVERLAP, max_chars // 5)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chars,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator=True,
    )

    chunks: list[Document] = []
    for page in pages:
        file_name = str(page.metadata.get("file", ""))
        title = str(page.metadata.get("title", ""))
        for heading, body in _sections(page):
            source = f"{title} › {heading}" if heading else title
            metadata = {
                "file": file_name,
                "title": title,
                "heading": heading,
                "source": source,
            }
            if len(body) <= max_chars:
                parts = [body]
            else:
                parts = [part.strip() for part in splitter.split_text(body) if part.strip()]
            chunks.extend(Document(page_content=part, metadata=dict(metadata))
                          for part in parts)
    return chunks


def build_index(
    client: PineconeClient,
    embeddings: Embeddings,
    collection: str = DEFAULT_HELP_NAMESPACE,
    folder: str | Path = "data/help",
) -> dict[str, int]:
    """Publish a complete Pinecone help revision (K3, K4, K5).

    Stable IDs make retries safe. The active revision only changes after its
    chunks are indexed, so a failed or overlapping rebuild cannot publish
    a partially written help center.
    """
    if not Path(folder).is_dir():
        raise ValueError(f"Help pages folder does not exist: {folder}")
    pages = load_help_pages(folder)
    chunks = split_pages(pages)
    texts = [chunk.page_content for chunk in chunks]
    vectors = embeddings.embed_documents(texts) if texts else []
    marker_vector = vectors[0] if vectors else embeddings.embed_query("QuickBasket help index")
    client.check_dimension(len(marker_vector))

    records = [
        {"values": vector, "metadata": {"text": chunk.page_content, **chunk.metadata}}
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    digest = sha256(json.dumps(records, sort_keys=True, allow_nan=False).encode("utf-8"))
    revision = digest.hexdigest()
    for position, record in enumerate(records):
        record["id"] = f"{revision}-{position}"
        record["metadata"]["help_revision"] = revision

    if records:
        for start in range(0, len(records), _UPSERT_BATCH_SIZE):
            last_lsn = client.upsert(collection, records[start:start + _UPSERT_BATCH_SIZE])
        client.query(collection, marker_vector, revision, 1, minimum_lsn=last_lsn)

    client.upsert(collection, [{
        "id": _ACTIVE_REVISION_ID,
        "values": marker_vector,
        "metadata": {"active_revision": revision},
    }])
    return {"pages": len(pages), "chunks": len(chunks)}


class HelpSearch:
    """Search the indexed help center and return the best matching chunks.

    The client and embedding model are passed in; the same embedding model
    must be used for building the index and for searching (K3).
    """

    def __init__(
        self,
        client: PineconeClient,
        embeddings: Embeddings,
        collection: str = DEFAULT_HELP_NAMESPACE,
        min_score: float = _DEFAULT_MIN_SCORE,
    ) -> None:
        """Remember the Pinecone client, embeddings, namespace and cutoff."""
        self.client = client
        self.embeddings = embeddings
        self.collection = collection
        self.min_score = float(min_score)

    def search(self, query: str) -> dict[str, Any]:
        """Return up to 3 help chunks for `query`, best first (K6, K7, K8).

        Returns:
            `{"found": bool, "results": [{"text", "source", "file", "score"}],
            "error": str or None}`. When the best score is below `min_score`,
            `found` is False and `results` is empty. When Pinecone cannot be
            reached, `found` is False with a clear `error` and no exception.
        """
        try:
            active = self.client.fetch(self.collection, _ACTIVE_REVISION_ID)
            if active is None:
                raise RuntimeError("The help index has not been built.")
            revision = active["metadata"]["active_revision"]
            hits = self.client.query(
                self.collection, self.embeddings.embed_query(query), revision, _MAX_RESULTS
            )
            results = [
                {
                    "text": hit["metadata"]["text"],
                    "source": hit["metadata"]["source"],
                    "file": hit["metadata"]["file"],
                    "score": float(hit["score"]),
                }
                for hit in hits
            ]
        except Exception:
            # K8: an unreachable or missing help index is reported, never raised.
            return {
                "found": False,
                "results": [],
                "error": (
                    "Help center search is unavailable right now. "
                    "Please try again later."
                ),
            }

        results.sort(key=lambda item: item["score"], reverse=True)
        results = results[:_MAX_RESULTS]

        # K7: weak matches are reported as not found instead of guessing.
        if not results or results[0]["score"] < self.min_score:
            return {"found": False, "results": [], "error": None}
        # K6: four decimals are plenty for a score and keep tool JSON clean
        # (a 16-digit float could look like a card number to the PII masker).
        for item in results:
            item["score"] = round(item["score"], 4)
        return {"found": True, "results": results, "error": None}
