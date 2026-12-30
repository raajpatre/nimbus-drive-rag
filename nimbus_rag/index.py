import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from nimbus_rag.drive import DriveDocument
from nimbus_rag.search import Chunk, Corpus, build_index


@dataclass
class IndexedDocument:
    document: DriveDocument
    chunks: list[tuple[str, list[float]]]
    content_version: str | None = None


@dataclass(frozen=True)
class CachedDocument:
    path: str
    model: str
    content_version: str | None
    chunk_count: int


@dataclass(frozen=True)
class ParseFailure:
    content_version: str
    reason: str


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS documents (
            doc_id TEXT PRIMARY KEY,
            file_name TEXT NOT NULL,
            source TEXT NOT NULL,
            content BLOB NOT NULL,
            embedding_model TEXT NOT NULL,
            indexed_chunks TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS folders (
            folder_id TEXT PRIMARY KEY
        );
        CREATE TABLE IF NOT EXISTS folder_documents (
            folder_id TEXT NOT NULL REFERENCES folders(folder_id),
            doc_id TEXT NOT NULL REFERENCES documents(doc_id),
            path TEXT NOT NULL,
            PRIMARY KEY (folder_id, doc_id)
        );
        CREATE TABLE IF NOT EXISTS document_revisions (
            doc_id TEXT PRIMARY KEY REFERENCES documents(doc_id),
            content_version TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS folder_parse_failures (
            folder_id TEXT NOT NULL REFERENCES folders(folder_id),
            doc_id TEXT NOT NULL,
            content_version TEXT NOT NULL,
            reason TEXT NOT NULL,
            PRIMARY KEY (folder_id, doc_id)
        );
    """)
    return connection


def store_document(connection: sqlite3.Connection, record: IndexedDocument, model: str) -> None:
    document = record.document
    connection.execute(
        """
        INSERT INTO documents
            (doc_id, file_name, source, content, embedding_model, indexed_chunks)
        VALUES (?, ?, 'gdrive', ?, ?, ?)
        ON CONFLICT(doc_id) DO UPDATE SET
            file_name = excluded.file_name,
            content = excluded.content,
            embedding_model = excluded.embedding_model,
            indexed_chunks = excluded.indexed_chunks
        """,
        (document.id, document.name, document.content, model, json.dumps(record.chunks)),
    )
    if record.content_version is None:
        connection.execute("DELETE FROM document_revisions WHERE doc_id = ?", (document.id,))
    else:
        connection.execute(
            """
            INSERT INTO document_revisions (doc_id, content_version) VALUES (?, ?)
            ON CONFLICT(doc_id) DO UPDATE SET content_version = excluded.content_version
            """,
            (document.id, record.content_version),
        )


def save(path: Path, record: IndexedDocument, model: str) -> None:
    with closing(connect(path)) as connection, connection:
        store_document(connection, record, model)


def folder_state(
    path: Path, folder_id: str
) -> tuple[dict[str, CachedDocument], dict[str, ParseFailure]]:
    with closing(connect(path)) as connection:
        rows = connection.execute(
            """
            SELECT doc_id, path, embedding_model, content_version, json_array_length(indexed_chunks)
            FROM folder_documents
            JOIN documents USING (doc_id)
            LEFT JOIN document_revisions USING (doc_id)
            WHERE folder_id = ?
            """,
            (folder_id,),
        ).fetchall()
        failures = connection.execute(
            """
            SELECT doc_id, content_version, reason FROM folder_parse_failures
            WHERE folder_id = ?
            """,
            (folder_id,),
        ).fetchall()
    return (
        {doc_id: CachedDocument(*fields) for doc_id, *fields in rows},
        {doc_id: ParseFailure(*fields) for doc_id, *fields in failures},
    )


def replace_folder(
    path: Path,
    folder_id: str,
    records: list[IndexedDocument],
    paths: dict[str, str],
    failures: dict[str, ParseFailure],
    model: str,
) -> None:
    with closing(connect(path)) as connection, connection:
        connection.execute("INSERT OR IGNORE INTO folders (folder_id) VALUES (?)", (folder_id,))
        connection.execute("DELETE FROM folder_documents WHERE folder_id = ?", (folder_id,))
        for record in records:
            store_document(connection, record, model)
        connection.executemany(
            "INSERT INTO folder_documents (folder_id, doc_id, path) VALUES (?, ?, ?)",
            ((folder_id, doc_id, source_path) for doc_id, source_path in paths.items()),
        )
        connection.execute("DELETE FROM folder_parse_failures WHERE folder_id = ?", (folder_id,))
        connection.executemany(
            """
            INSERT INTO folder_parse_failures (folder_id, doc_id, content_version, reason)
            VALUES (?, ?, ?, ?)
            """,
            ((folder_id, doc_id, failure.content_version, failure.reason)
             for doc_id, failure in failures.items()),
        )


def load(path: Path, item_id: str, *, folder: bool) -> Corpus | None:
    with closing(connect(path)) as connection:
        if folder:
            rows = connection.execute(
                """
                SELECT folder_documents.path, documents.embedding_model, documents.indexed_chunks
                FROM folders
                LEFT JOIN folder_documents USING (folder_id)
                LEFT JOIN documents USING (doc_id)
                WHERE folders.folder_id = ?
                ORDER BY folder_documents.path
                """,
                (item_id,),
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT file_name, embedding_model, indexed_chunks FROM documents WHERE doc_id = ?",
                (item_id,),
            ).fetchall()

    if not rows:
        return None
    return materialize(tuple(rows))


@lru_cache(maxsize=4)
def materialize(rows: tuple[tuple[str | None, str | None, str | None], ...]) -> Corpus:
    # Each key is one SQLite snapshot. Renames, deletions, and edits select a new index.
    models = set()
    chunks = []
    embeddings = []
    for source, model, raw_chunks in rows:
        if source is None or model is None or raw_chunks is None:
            continue
        models.add(model)
        for text, vector in json.loads(raw_chunks):
            chunks.append(Chunk(source, text))
            embeddings.append(vector)
    vectors = build_index(embeddings) if embeddings and len(models) == 1 else None
    return Corpus(frozenset(models), tuple(chunks), vectors)
