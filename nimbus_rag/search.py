import re
from dataclasses import dataclass

import faiss
import numpy as np


IDENTIFIER = re.compile(r"\b(?:[a-z]+\d[a-z0-9]*|\d+[a-z][a-z0-9]*)\b", re.IGNORECASE)
HISTORICAL_QUERY = re.compile(
    r"\b(?:archive\w*|histor\w*|previous|older|former|superseded|20\d{2})\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Chunk:
    path: str
    text: str


@dataclass(frozen=True)
class Corpus:
    embedding_models: frozenset[str]
    chunks: tuple[Chunk, ...]
    vectors: faiss.IndexFlatIP | None


def build_index(embeddings: list[list[float]]) -> faiss.IndexFlatIP:
    vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def retrieve(
    query: str,
    query_vector: list[float],
    corpus: Corpus,
    limit: int = 5,
    *,
    folder_path: str | None = None,
    file_name: str | None = None,
    include_archived: bool | None = None,
) -> list[Chunk]:
    vector_index = corpus.vectors
    if vector_index is None:
        return []

    folder = folder_path.strip("/").casefold() if folder_path else ""
    folder_prefix = f"{folder}/" if folder else ""
    filename = file_name.casefold() if file_name else ""
    if include_archived is None:
        include_archived = folder == "archive" or folder.startswith("archive/") or bool(
            HISTORICAL_QUERY.search(query)
        )

    candidates = [
        position for position, chunk in enumerate(corpus.chunks)
        if (include_archived or not chunk.path.casefold().startswith("archive/"))
        and chunk.path.casefold().startswith(folder_prefix)
        and (not filename or chunk.path.rsplit("/", 1)[-1].casefold() == filename)
    ]

    # An exact grade or file code narrows retrieval when it appears in the index.
    identifiers = {token.casefold() for token in IDENTIFIER.findall(query)}
    if identifiers:
        exact_matches = [
            position for position in candidates
            if identifiers.intersection(
                token.casefold() for token in IDENTIFIER.findall(corpus.chunks[position].text)
            )
        ]
        if exact_matches:
            candidates = exact_matches
    if not candidates:
        return []

    normalized_query = np.ascontiguousarray([query_vector], dtype=np.float32)
    faiss.normalize_L2(normalized_query)
    selector = faiss.IDSelectorBatch(np.asarray(candidates, dtype=np.int64))
    scores, indices = vector_index.search(
        normalized_query, len(candidates), params=faiss.SearchParameters(sel=selector)
    )
    # Keep the original source order on ties.
    order = np.lexsort((indices[0], -scores[0]))
    by_text = {}
    for position in indices[0][order]:
        chunk = corpus.chunks[position]
        existing = by_text.get(chunk.text)
        if existing is None or (
            existing.path.casefold().startswith("archive/")
            and not chunk.path.casefold().startswith("archive/")
        ):
            by_text[chunk.text] = chunk
    return list(by_text.values())[:limit]
