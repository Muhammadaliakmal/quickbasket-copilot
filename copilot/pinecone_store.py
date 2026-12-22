"""Pinecone REST operations for the customer help index."""

import re
from functools import cached_property
from time import monotonic, sleep
from typing import Any

import httpx


class PineconeClient:
    """Access a provisioned Pinecone serverless index from the backend."""

    def __init__(
        self, index_name: str, api_key: str, *, transport: httpx.BaseTransport | None = None
    ) -> None:
        """Configure the client without making a network request."""
        if not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,43}[a-z0-9])?", index_name):
            raise RuntimeError("PINECONE_INDEX must be a valid Pinecone index name.")
        self.index_name = index_name
        self._http = httpx.Client(
            headers={"Api-Key": api_key, "X-Pinecone-Api-Version": "2025-10"},
            timeout=10.0,
            transport=transport,
        )

    def close(self) -> None:
        """Release the client's HTTP connections."""
        self._http.close()

    def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        """Report failures without exposing request headers or provider bodies."""
        try:
            response = self._http.request(method, url, **kwargs)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"Pinecone returned HTTP {exc.response.status_code}. "
                "Check PINECONE_API_KEY, PINECONE_INDEX, and service limits."
            ) from None
        except httpx.RequestError:
            raise RuntimeError("Could not connect to Pinecone.") from None
        return response

    @cached_property
    def _index(self) -> tuple[str, int]:
        """Resolve and cache the index host and its validated vector dimension."""
        url = f"https://api.pinecone.io/indexes/{self.index_name}"
        index = self._request("GET", url).json()
        if not index["status"]["ready"]:
            raise RuntimeError("The Pinecone index is not ready yet.")
        if index["metric"] != "cosine" or "serverless" not in index["spec"]:
            raise RuntimeError("PINECONE_INDEX must be a serverless index with cosine similarity.")
        host = index["host"]
        if not re.fullmatch(r"[a-z0-9.-]+\.pinecone\.io", host):
            raise RuntimeError("Pinecone returned an invalid index hostname.")
        return f"https://{host}", int(index["dimension"])

    def check_dimension(self, dimension: int) -> None:
        """Verify this index can store and query the configured embeddings."""
        _, expected = self._index
        if dimension != expected:
            raise RuntimeError(
                f"Pinecone index dimension is {expected}, but the embedding has {dimension} "
                "values. Match the index dimension to EMBEDDING_DIM."
            )

    def upsert(self, namespace: str, records: list[dict[str, Any]]) -> int:
        """Write a batch of records and return its log sequence number."""
        host, _ = self._index
        response = self._request(
            "POST", f"{host}/vectors/upsert", json={"namespace": namespace, "vectors": records}
        )
        if response.json()["upsertedCount"] != len(records):
            raise RuntimeError("Pinecone did not store every help record in the batch.")
        return int(response.headers["x-pinecone-request-lsn"])

    def fetch(self, namespace: str, record_id: str) -> dict[str, Any] | None:
        """Return a record by its ID, if it exists in the namespace."""
        host, _ = self._index
        response = self._request(
            "GET", f"{host}/vectors/fetch", params={"namespace": namespace, "ids": record_id}
        )
        return response.json().get("vectors", {}).get(record_id)

    def query(
        self, namespace: str, vector: list[float], revision: str, limit: int,
        *, minimum_lsn: int = 0,
    ) -> list[dict[str, Any]]:
        """Query a published revision, waiting briefly for its writes if needed."""
        self.check_dimension(len(vector))
        host, _ = self._index
        body = {
            "namespace": namespace,
            "vector": vector,
            "topK": limit,
            "includeMetadata": True,
            "filter": {"help_revision": {"$eq": revision}},
        }
        deadline = monotonic() + 15
        while True:
            response = self._request("POST", f"{host}/query", json=body)
            if int(response.headers.get("x-pinecone-max-indexed-lsn", 0)) >= minimum_lsn:
                return response.json().get("matches", [])
            if monotonic() >= deadline:
                raise RuntimeError("Pinecone is still indexing the help records. Try again shortly.")
            sleep(0.5)
