import asyncio
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from zipfile import BadZipFile

import httpx
from docx.opc.exceptions import PackageNotFoundError
from googleapiclient.errors import HttpError
from lxml.etree import XMLSyntaxError
from pydantic import BaseModel
from pypdf.errors import PdfReadError

from nimbus_rag import drive, index, models
from nimbus_rag.documents import NO_EXTRACTABLE_TEXT, chunk_document
from nimbus_rag.ocr import PdfOcrError


DOCUMENT_ERRORS = (ValueError, PdfReadError, BadZipFile, PackageNotFoundError, XMLSyntaxError)
BATCH_SIZE = 4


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


@dataclass(frozen=True)
class Skip:
    reason: str
    cache: bool = False


async def embed_document(
    client: httpx.AsyncClient,
    document: drive.DriveDocument,
    chunks: list[str],
    *,
    content_version: str | None = None,
    include_filename: bool = False,
) -> index.IndexedDocument:
    texts = [f"{document.name}\n{chunk}" for chunk in chunks] if include_filename else chunks
    embeddings = await models.embed_documents(client, texts)
    return index.IndexedDocument(document, list(zip(chunks, embeddings, strict=True)), content_version)


async def sync_file(file_id: str, db_path: Path) -> SyncResult:
    document = await asyncio.to_thread(drive.fetch_document, file_id)
    chunks = await asyncio.to_thread(chunk_document, document)
    async with httpx.AsyncClient(timeout=120) as client:
        record = await embed_document(client, document, chunks, include_filename=True)
    await asyncio.to_thread(index.save, db_path, record, models.EMBEDDING_MODEL)
    return SyncResult(doc_id=document.id, file_name=document.name, chunks_indexed=len(chunks))


async def process_file(
    client: httpx.AsyncClient,
    download: Callable[[drive.DriveFile], Awaitable[drive.DriveDocument]],
    item: drive.DriveFile,
) -> index.IndexedDocument | Skip:
    try:
        document = await download(item)
        chunks = await asyncio.to_thread(chunk_document, document)
    except HttpError as exc:
        if exc.resp.status not in (403, 404):
            raise
        return Skip("File unavailable or download denied.")
    except PdfOcrError as exc:
        return Skip(str(exc))
    except DOCUMENT_ERRORS as exc:
        return Skip(str(exc), cache=True)

    return await embed_document(client, document, chunks, content_version=item.content_version)


async def sync_folder(folder_id: str, db_path: Path) -> FolderSyncResult:
    loop = asyncio.get_running_loop()
    # The Drive client owns a blocking transport that must stay on one thread.
    drive_worker = ThreadPoolExecutor(max_workers=1)
    run_drive = partial(loop.run_in_executor, drive_worker)
    try:
        service = await run_drive(drive.drive_service)
        try:
            files = await run_drive(service.files)
            listing = await run_drive(drive.scan_folder, files, folder_id)
            download = partial(run_drive, drive.download_document, files)
            return await sync_listing(folder_id, listing, download, db_path)
        finally:
            await run_drive(service.close)
    finally:
        drive_worker.shutdown(wait=False, cancel_futures=True)


async def sync_listing(
    folder_id: str,
    listing: drive.FolderListing,
    download: Callable[[drive.DriveFile], Awaitable[drive.DriveDocument]],
    db_path: Path,
) -> FolderSyncResult:
    model = models.EMBEDDING_MODEL
    previous, previous_failures = await asyncio.to_thread(index.folder_state, db_path, folder_id)
    records = []
    paths = {}
    failures = {}
    skipped = []
    pending = []
    reused_chunks = 0

    for item in listing.files:
        cached = previous.get(item.id)
        if (
            item.content_version and cached
            and cached.content_version == item.content_version and cached.model == model
        ):
            paths[item.id] = item.path
            reused_chunks += cached.chunk_count
            continue

        failure = previous_failures.get(item.id)
        if failure and failure.content_version == item.content_version:
            # Retry PDFs rejected by the text-only parser before OCR was available.
            if item.mime_type != drive.PDF or failure.reason != NO_EXTRACTABLE_TEXT:
                failures[item.id] = failure
                skipped.append(SkippedFile(path=item.path, reason=failure.reason))
                continue

        if item.mime_type not in drive.SUPPORTED_MIME_TYPES:
            skipped.append(
                SkippedFile(path=item.path, reason=f"Unsupported Google Drive MIME type: {item.mime_type}")
            )
            continue
        pending.append(item)

    if pending:
        async with httpx.AsyncClient(timeout=120) as client:
            for offset in range(0, len(pending), BATCH_SIZE):
                batch = pending[offset:offset + BATCH_SIZE]
                # Drain each batch before committing or reporting a processing failure.
                results = await asyncio.gather(
                    *(process_file(client, download, item) for item in batch),
                    return_exceptions=True,
                )
                for item, result in zip(batch, results, strict=True):
                    if isinstance(result, BaseException):
                        raise result
                    if isinstance(result, Skip):
                        skipped.append(SkippedFile(path=item.path, reason=result.reason))
                        if result.cache and item.content_version:
                            failures[item.id] = index.ParseFailure(item.content_version, result.reason)
                    else:
                        records.append(result)
                        paths[item.id] = item.path

    await asyncio.to_thread(
        index.replace_folder, db_path, folder_id, records, paths, failures, model
    )
    return FolderSyncResult(
        folder_id=listing.id,
        folder_name=listing.name,
        folders_scanned=listing.folders_scanned,
        files_found=len(listing.files),
        documents_indexed=len(paths),
        chunks_indexed=reused_chunks + sum(len(record.chunks) for record in records),
        files_downloaded=len(pending),
        documents_reembedded=len(records),
        documents_reused=len(paths) - len(records),
        paths_updated=sum(
            previous[doc_id].path != path for doc_id, path in paths.items() if doc_id in previous
        ),
        documents_removed=len(previous.keys() - paths.keys()),
        skipped=sorted(skipped, key=lambda file: file.path.casefold()),
    )
