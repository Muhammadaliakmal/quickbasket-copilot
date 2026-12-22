"""Help center knowledge base (Feature 4: K1-K8).

Loads the help center Markdown pages, splits them into section-sized chunks,
stores their embeddings in Qdrant and searches them for the customer
assistant. The embedding model and Qdrant client are always passed in from
`copilot.config`, so tests can use the offline fakes (G18).
"""
import re
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

# K2: a little overlap keeps a sentence split across two chunks searchable.
_MAX_CHUNK_OVERLAP = 100
# K6: the search returns at most this many chunks, best first.
_MAX_RESULTS = 3
# K7: used when the caller does not pass a cutoff.
_DEFAULT_MIN_SCORE = 0.6
# The fixed collection name from TECH-REQUIREMENTS section 3.
_DEFAULT_COLLECTION = "quickbasket_help"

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
    client: QdrantClient,
    embeddings: Embeddings,
    collection: str = _DEFAULT_COLLECTION,
    folder: str | Path = "data/help",
) -> dict[str, int]:
    """Rebuild the help center collection from scratch (K3, K4, K5).

    Deletes the collection if it exists, creates it with the embedding size
    returned by `embeddings`, and stores every chunk. Running it twice gives
    the same page and chunk counts with no duplicates.

    Args:
        client: Qdrant client (cloud or local) from `get_vector_client`.
        embeddings: embedding model from `get_embeddings` (or a test fake).
        collection: Qdrant collection name.
        folder: folder holding the help center Markdown pages.

    Returns:
        `{"pages": number of pages, "chunks": number of stored chunks}`.
    """
    pages = load_help_pages(folder)
    chunks = split_pages(pages)

    # K3/K4: ask the same embedding model for its vector size so the
    # collection accepts the vectors it will store.
    vector_size = len(embeddings.embed_query("QuickBasket help index size check"))

    if client.collection_exists(collection):
        client.delete_collection(collection)
    client.create_collection(
        collection_name=collection,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )

    if chunks:
        store = QdrantVectorStore(
            client=client,
            collection_name=collection,
            embedding=embeddings,
        )
        store.add_documents(chunks)

    return {"pages": len(pages), "chunks": len(chunks)}


class HelpSearch:
    """Search the indexed help center and return the best matching chunks.

    The client and embedding model are passed in; the same embedding model
    must be used for building the index and for searching (K3).
    """

    def __init__(
        self,
        client: QdrantClient,
        embeddings: Embeddings,
        collection: str = _DEFAULT_COLLECTION,
        min_score: float = _DEFAULT_MIN_SCORE,
    ) -> None:
        """Remember the Qdrant client, embeddings, collection and cutoff."""
        self.client = client
        self.embeddings = embeddings
        self.collection = collection
        self.min_score = float(min_score)

    def search(self, query: str) -> dict[str, Any]:
        """Return up to 3 help chunks for `query`, best first (K6, K7, K8).

        Returns:
            `{"found": bool, "results": [{"text", "source", "file", "score"}],
            "error": str or None}`. When the best score is below `min_score`,
            `found` is False and `results` is empty. When Qdrant cannot be
            reached, `found` is False with a clear `error` and no exception.
        """
        try:
            store = QdrantVectorStore(
                client=self.client,
                collection_name=self.collection,
                embedding=self.embeddings,
            )
            hits = store.similarity_search_with_score(query, k=_MAX_RESULTS)
        except Exception:
            # K8: an unreachable or missing collection is reported, never raised.
            return {
                "found": False,
                "results": [],
                "error": (
                    "Help center search is unavailable right now. "
                    "Please try again later."
                ),
            }

        results = [
            {
                "text": document.page_content,
                "source": str(document.metadata.get("source", "")),
                "file": str(document.metadata.get("file", "")),
                "score": float(score),
            }
            for document, score in hits
        ]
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
