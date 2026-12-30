import asyncio
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import httpx
from fastapi import FastAPI, HTTPException
from google.auth.exceptions import GoogleAuthError
from googleapiclient.errors import HttpError
from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError

from nimbus_rag import index, ingestion, models, search


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.sync_lock = asyncio.Lock()
    yield


app = FastAPI(title="Nimbus Drive RAG", version="0.5.0", lifespan=lifespan)
NO_ANSWER = "I couldn't find that in the synced documents."
BARE_DURATION = re.compile(
    r"(\d+\s+(?:(?:business|calendar|working)\s+)?(?:days?|weeks?|months?|years?))\.?",
    re.IGNORECASE,
)


class SearchFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder_path: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] | None = None
    file_name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] | None = None
    include_archived: bool | None = None


class Question(BaseModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    filters: SearchFilters | None = None


class Answer(BaseModel):
    answer: str
    sources: list[str]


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


@app.post("/sync-drive", response_model=ingestion.SyncResult | ingestion.FolderSyncResult)
async def sync_drive() -> ingestion.SyncResult | ingestion.FolderSyncResult:
    item_id, folder = configured_target()
    async with app.state.sync_lock:
        try:
            if folder:
                return await ingestion.sync_folder(item_id, index_path())
            return await ingestion.sync_file(item_id, index_path())
        except (FileNotFoundError, GoogleAuthError) as exc:
            raise HTTPException(503, "Run python -m nimbus_rag.drive to authorize Drive.") from exc
        except HttpError as exc:
            status = exc.resp.status
            if status in (403, 404):
                raise HTTPException(status, "Check the Drive ID and access.") from exc
            raise HTTPException(502, "Google Drive could not return the requested data.") from exc
        except httpx.HTTPError as exc:
            raise HTTPException(502, "Ollama embedding failed. Check the server and model.") from exc
        except ingestion.DOCUMENT_ERRORS as exc:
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
        filters = question.filters or SearchFilters()
        context = search.retrieve(
            question.query,
            query_vector,
            stored,
            folder_path=filters.folder_path,
            file_name=filters.file_name,
            include_archived=filters.include_archived,
        )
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
