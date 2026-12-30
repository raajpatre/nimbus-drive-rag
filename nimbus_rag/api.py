import os
import re
from pathlib import Path
from threading import Lock
from typing import Annotated
from zipfile import BadZipFile

import httpx
from docx.opc.exceptions import PackageNotFoundError
from fastapi import FastAPI, HTTPException
from google.auth.exceptions import GoogleAuthError
from googleapiclient.errors import HttpError
from lxml.etree import XMLSyntaxError
from pydantic import BaseModel, StringConstraints, ValidationError
from pypdf.errors import PdfReadError

from nimbus_rag import drive, index, models, search
from nimbus_rag.documents import NO_EXTRACTABLE_TEXT, chunk_document
from nimbus_rag.ocr import PdfOcrError


app = FastAPI(title="Nimbus Drive RAG", version="0.4.0")
sync_lock = Lock()
DOCUMENT_ERRORS = (ValueError, PdfReadError, BadZipFile, PackageNotFoundError, XMLSyntaxError)
NO_ANSWER = "I couldn't find that in the synced documents."
BARE_DURATION = re.compile(
    r"(\d+\s+(?:(?:business|calendar|working)\s+)?(?:days?|weeks?|months?|years?))\.?",
    re.IGNORECASE,
)


class Question(BaseModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class Answer(BaseModel):
    answer: str
    sources: list[str]


class SyncResult(BaseModel):
    doc_id: str
    file_name: str
    source: str = "gdrive"
    chunks_indexed: int


class SkippedFile(BaseModel):
    path: str
    reason: str


class FolderSyncResult(BaseModel):
    folder_id: str
    folder_name: str
    source: str = "gdrive"
    folders_scanned: int
    files_found: int
    documents_indexed: int
    chunks_indexed: int
    files_downloaded: int
    documents_reembedded: int
    documents_reused: int
    paths_updated: int
    documents_removed: int
    skipped: list[SkippedFile]


def configured_target() -> tuple[str, bool]:
    folder_id = os.getenv("DRIVE_FOLDER_ID", "").strip()
    if folder_id:
        return folder_id, True
    file_id = os.getenv("DRIVE_FILE_ID", "").strip()
    if file_id:
        return file_id, False
    raise HTTPException(503, "Set DRIVE_FOLDER_ID or DRIVE_FILE_ID to the Google Drive ID.")


def index_path() -> Path:
    return Path(os.getenv("NIMBUS_DB_PATH", "data/nimbus.sqlite3"))


def embed_document(
    document: drive.DriveDocument,
    chunks: list[str],
    *,
    content_version: str | None = None,
    include_filename: bool = False,
) -> index.IndexedDocument:
    texts = [f"{document.name}\n{chunk}" for chunk in chunks] if include_filename else chunks
    try:
        embeddings = models.embed(texts)
    except httpx.HTTPError as exc:
        raise HTTPException(502, "Ollama embedding failed. Check the server and model.") from exc
    return index.IndexedDocument(document, list(zip(chunks, embeddings, strict=True)), content_version)


def sync_file(file_id: str) -> SyncResult:
    document = drive.fetch_document(file_id)
    chunks = chunk_document(document)
    record = embed_document(document, chunks, include_filename=True)
    index.save(index_path(), record, models.EMBEDDING_MODEL)
    return SyncResult(doc_id=document.id, file_name=document.name, chunks_indexed=len(chunks))


def sync_folder(folder_id: str) -> FolderSyncResult:
    files = drive.drive_service().files()
    listing = drive.scan_folder(files, folder_id)
    db_path = index_path()
    model = models.EMBEDDING_MODEL
    previous, previous_failures = index.folder_state(db_path, folder_id)
    records = []
    paths = {}
    failures = {}
    skipped = []
    downloads = 0
    paths_updated = 0
    reused_chunks = 0

    for item in listing.files:
        cached = previous.get(item.id)
        if item.content_version and cached and cached.content_version == item.content_version and cached.model == model:
            paths[item.id] = item.path
            reused_chunks += cached.chunk_count
            paths_updated += cached.path != item.path
            continue

        failure = previous_failures.get(item.id)
        if failure and failure.content_version == item.content_version:
            # Retry PDFs rejected by the text-only parser before OCR was available.
            if item.mime_type != drive.PDF or failure.reason != NO_EXTRACTABLE_TEXT:
                failures[item.id] = failure
                skipped.append(SkippedFile(path=item.path, reason=failure.reason))
                continue

        if item.mime_type not in drive.SUPPORTED_MIME_TYPES:
            skipped.append(SkippedFile(path=item.path, reason=f"Unsupported Google Drive MIME type: {item.mime_type}"))
            continue

        try:
            downloads += 1
            document = drive.download_document(files, item)
            chunks = chunk_document(document)
        except HttpError as exc:
            if exc.resp.status not in (403, 404):
                raise
            skipped.append(SkippedFile(path=item.path, reason="File unavailable or download denied."))
            continue
        except PdfOcrError as exc:
            skipped.append(SkippedFile(path=item.path, reason=str(exc)))
            continue
        except DOCUMENT_ERRORS as exc:
            reason = str(exc)
            skipped.append(SkippedFile(path=item.path, reason=reason))
            if item.content_version:
                failures[item.id] = index.ParseFailure(item.content_version, reason)
            continue
        records.append(embed_document(document, chunks, content_version=item.content_version))
        paths[item.id] = item.path
        paths_updated += cached is not None and cached.path != item.path

    index.replace_folder(db_path, folder_id, records, paths, failures, model)
    return FolderSyncResult(
        folder_id=listing.id,
        folder_name=listing.name,
        folders_scanned=listing.folders_scanned,
        files_found=len(listing.files),
        documents_indexed=len(paths),
        chunks_indexed=reused_chunks + sum(len(record.chunks) for record in records),
        files_downloaded=downloads,
        documents_reembedded=len(records),
        documents_reused=len(paths) - len(records),
        paths_updated=paths_updated,
        documents_removed=len(previous.keys() - paths.keys()),
        skipped=skipped,
    )


@app.post("/sync-drive", response_model=SyncResult | FolderSyncResult)
def sync_drive() -> SyncResult | FolderSyncResult:
    item_id, folder = configured_target()
    with sync_lock:
        try:
            return sync_folder(item_id) if folder else sync_file(item_id)
        except (FileNotFoundError, GoogleAuthError) as exc:
            raise HTTPException(503, "Run python -m nimbus_rag.drive to authorize Drive.") from exc
        except HttpError as exc:
            status = exc.resp.status
            if status in (403, 404):
                raise HTTPException(status, "Check the Drive ID and access.") from exc
            raise HTTPException(502, "Google Drive could not return the requested data.") from exc
        except DOCUMENT_ERRORS as exc:
            raise HTTPException(422, str(exc)) from exc
        except (OSError, RuntimeError) as exc:
            raise HTTPException(502, "Could not complete the Google Drive sync.") from exc


@app.post("/ask", response_model=Answer)
def ask(question: Question) -> Answer:
    item_id, folder = configured_target()
    stored = index.load(index_path(), item_id, folder=folder)
    if stored is None:
        raise HTTPException(409, "Sync the configured Drive target before asking questions.")

    if not stored.chunks:
        return Answer(answer=NO_ANSWER, sources=[])
    if stored.embedding_models != {models.EMBEDDING_MODEL}:
        raise HTTPException(409, "Re-sync the Drive target after changing the embedding model.")

    try:
        query_vector, = models.embed([question.query], query=True)
        context = search.retrieve(question.query, query_vector, stored)
        if not context:
            return Answer(answer=NO_ANSWER, sources=[])
        result = models.answer_from_context(question.query, context, cite_excerpts=folder)
    except (httpx.HTTPError, ValidationError) as exc:
        raise HTTPException(502, "Ollama could not answer. Check the server and models.") from exc

    cited_chunks = [
        context[source_id - 1]
        for source_id in result.source_ids
        if 1 <= source_id <= len(context)
    ]
    if not result.answer or not result.answer.strip() or not cited_chunks:
        return Answer(answer=NO_ANSWER, sources=[])
    answer = complete_duration(result.answer.strip(), cited_chunks)
    return Answer(answer=answer, sources=list(dict.fromkeys(chunk.path for chunk in cited_chunks)))


def complete_duration(answer: str, cited_chunks: list[search.Chunk]) -> str:
    match = BARE_DURATION.fullmatch(answer)
    if not match:
        return answer

    duration = " ".join(match[1].split())
    # Require every occurrence of the duration in the cited excerpts to agree.
    clause = re.compile(
        rf"(?<![\w.,]){re.escape(duration)}\b"
        r"(?: from (?:the )?(?P<date>[a-z]+(?:[ -][a-z]+){0,3} date)(?= *[.,;)]|$))?",
        re.IGNORECASE,
    )
    dates = {
        occurrence["date"].lower() if occurrence["date"] else None
        for chunk in cited_chunks
        for line in chunk.text.splitlines()
        for occurrence in clause.finditer(" ".join(line.split()))
    }
    if len(dates) == 1 and None not in dates:
        return f"{duration} from the {dates.pop()}"
    return answer
