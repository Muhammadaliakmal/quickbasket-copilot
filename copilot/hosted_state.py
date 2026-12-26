"""Keep QuickBasket's SQLite files and sessions across Vercel invocations."""

import io
import os
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

import httpx
from fastapi import FastAPI
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

_FILES = ("quickbasket.db", "staff-chat.db", "customer-chat.db", "sessions.json", "logs/copilot.jsonl")
_TOKEN_PREFIX = re.compile(r"vercel_blob_rw_([a-zA-Z0-9]+)_")
_BLOB_API = "https://vercel.com/api/blob/"


class StateUnavailable(RuntimeError):
    """The hosted state could not be read or committed safely."""


class StateConflict(StateUnavailable):
    """Another request committed a newer state version first."""


@dataclass(frozen=True)
class Snapshot:
    """The current workspace archive and its authoritative revision."""

    body: bytes
    etag: str | None


@dataclass(frozen=True)
class StateFiles:
    """Private, request-scoped paths for the files in a workspace snapshot."""

    root: Path

    @property
    def database(self) -> Path:
        """Shared ledger for customer and staff tickets and refunds."""
        return self.root / "quickbasket.db"

    @property
    def log(self) -> Path:
        """Masked event log visible to the staff tools."""
        return self.root / "logs/copilot.jsonl"

    @property
    def sessions(self) -> Path:
        """Hashed sessions and per-customer rate limit data."""
        return self.root / "sessions.json"

    def checkpoint(self, *, customer: bool) -> Path:
        """Choose isolated SQLite databases for staff and customer chat history."""
        return self.root / ("customer-chat.db" if customer else "staff-chat.db")


class BlobState:
    """Read and conditionally replace a private Vercel Blob workspace."""

    def __init__(self, pathname: str, token: str, client: httpx.Client | None = None) -> None:
        match = _TOKEN_PREFIX.match(token)
        if not match:
            raise StateUnavailable("Private Vercel Blob credentials are missing or invalid.")
        self.pathname = pathname
        self.origin = f"https://{match[1].lower()}.private.blob.vercel-storage.com"
        self.headers = {"Authorization": f"Bearer {token}"}
        self.store_id = match[1]
        self.client = client or httpx.Client(timeout=10, follow_redirects=False)

    def load(self) -> Snapshot:
        """Read state directly from origin so revoked sessions stay revoked."""
        try:
            response = self.client.get(
                f"{self.origin}/{self.pathname}",
                headers={**self.headers, "Cache-Control": "no-cache"},
                params={"cache": "0"},
            )
        except httpx.TransportError:
            raise StateUnavailable("Could not read the hosted workspace.") from None
        if response.status_code == 404:
            return Snapshot(b"", None)
        etag = response.headers.get("etag")
        if response.status_code != 200 or not etag:
            raise StateUnavailable("Could not read the hosted workspace.")
        return Snapshot(response.content, etag)

    def save(self, previous: Snapshot, body: bytes) -> None:
        """Commit only if the workspace is still at the revision this request read."""
        headers = {
            **self.headers,
            "x-api-version": "13",
            "x-vercel-blob-store-id": self.store_id,
            "x-vercel-blob-access": "private",
            "x-content-type": "application/zip",
            "x-add-random-suffix": "0",
            "x-allow-overwrite": "1" if previous.etag else "0",
        }
        if previous.etag:
            headers["x-if-match"] = previous.etag
        try:
            response = self.client.put(_BLOB_API, params={"pathname": self.pathname},
                                       headers=headers, content=body)
        except httpx.TransportError:
            raise StateUnavailable("Could not commit the hosted workspace.") from None
        if response.status_code in {409, 412} or (
            not previous.etag and response.status_code == 400 and "already exists" in response.text
        ):
            raise StateConflict("Another request updated the workspace. Please try again.")
        if not response.is_success:
            raise StateUnavailable("Could not commit the hosted workspace.")


def configured_blob_state() -> BlobState | None:
    """Use private hosted storage only when explicitly configured."""
    pathname = os.getenv("QUICKBASKET_STATE_BLOB", "").strip()
    if not pathname:
        return None
    return BlobState(pathname, os.getenv("BLOB_READ_WRITE_TOKEN", ""))


@contextmanager
def unpack(snapshot: Snapshot) -> Iterator[StateFiles]:
    """Unpack only known application files into an isolated private directory."""
    with TemporaryDirectory(prefix="quickbasket-") as directory:
        root = Path(directory)
        if snapshot.body:
            try:
                with ZipFile(io.BytesIO(snapshot.body)) as archive:
                    for name in _FILES:
                        if name in archive.namelist():
                            path = root / name
                            path.parent.mkdir(parents=True, exist_ok=True)
                            path.write_bytes(archive.read(name))
            except (BadZipFile, OSError):
                raise StateUnavailable("Could not open the hosted workspace.") from None
        yield StateFiles(root)


def pack(files: StateFiles) -> bytes:
    """Archive the closed SQLite files, session state, and masked event log."""
    stream = io.BytesIO()
    with ZipFile(stream, "w") as archive:
        for name in _FILES:
            path = files.root / name
            if path.is_file():
                archive.writestr(ZipInfo(name), path.read_bytes(), compress_type=ZIP_DEFLATED)
    return stream.getvalue()


def commit(blob: BlobState, previous: Snapshot, files: StateFiles) -> None:
    """Publish modified files together and skip byte-identical writes."""
    content = pack(files)
    if content != previous.body:
        blob.save(previous, content)


class HostedRequests:
    """Finish the hosted state commit before sending a successful API response."""

    def __init__(self, app: ASGIApp, blob: BlobState, factory: Callable[[StateFiles], FastAPI]) -> None:
        self.app = app
        self.blob = blob
        self.factory = factory

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] not in {"GET", "POST"}
            or not scope["path"].startswith("/api/")
            or scope["path"] == "/api/health"
        ):
            await self.app(scope, receive, send)
            return

        messages: list[Message] = []

        async def buffer(message: Message) -> None:
            messages.append(message)

        try:
            snapshot = await run_in_threadpool(self.blob.load)
            with unpack(snapshot) as files:
                app = self.factory(files)
                async with app.router.lifespan_context(app):
                    await app(scope, receive, buffer)
                # Wrong login attempts also need to persist for G16.
                if scope["method"] == "POST" and messages[0]["status"] < 500:
                    await run_in_threadpool(commit, self.blob, snapshot, files)
        except StateConflict as exc:
            await JSONResponse({"detail": str(exc)}, status_code=409)(scope, receive, send)
            return
        except StateUnavailable as exc:
            await JSONResponse({"detail": str(exc)}, status_code=503)(scope, receive, send)
            return

        for message in messages:
            await send(message)
