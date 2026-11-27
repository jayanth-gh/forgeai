"""Semantic retrieval over supported ForgeAI document chunks."""

import csv
import io
from pathlib import Path
import threading
from typing import Any

import faiss
import numpy as np
from fastembed import TextEmbedding

from src.schemas import RetrievalConfig


DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
_embedding_models: dict[str, TextEmbedding] = {}
_embedding_models_lock = threading.Lock()


def _get_embedding_model(model_name: str) -> TextEmbedding:
    with _embedding_models_lock:
        if model_name not in _embedding_models:
            _embedding_models[model_name] = TextEmbedding(model_name=model_name)
        return _embedding_models[model_name]


def _csv_row_text(row: list[str]) -> str:
    output = io.StringIO(newline="")
    csv.writer(output, lineterminator="\n").writerow(row)
    return output.getvalue()


def _chunk_csv(text: str, chunk_size: int) -> list[str]:
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return []

    header = _csv_row_text(rows[0]).rstrip("\n")
    header_length = len(header) + 1
    chunks: list[str] = []
    current_rows: list[str] = []
    current_length = header_length

    for row in rows[1:]:
        row_text = _csv_row_text(row)
        if current_rows and current_length + len(row_text) > chunk_size:
            chunks.append(header + "\n" + "".join(current_rows).rstrip("\n"))
            current_rows = []
            current_length = header_length
        current_rows.append(row_text)
        current_length += len(row_text)

    if current_rows or not chunks:
        chunks.append(header + "\n" + "".join(current_rows).rstrip("\n"))
    return chunks


def _chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if not text:
        return []
    step = max(1, chunk_size - chunk_overlap)
    return [
        text[start : start + chunk_size]
        for start in range(0, len(text), step)
        if text[start : start + chunk_size].strip()
    ]


class RAGRetriever:
    """Chunk, embed, and search documents with cosine-similarity scoring."""

    def __init__(
        self,
        documents: list[dict[str, Any]],
        config: RetrievalConfig,
    ) -> None:
        self.config = config
        self.chunks: list[dict[str, Any]] = []
        self.index: faiss.IndexFlatIP | None = None
        self._model: TextEmbedding | None = None

        for document in documents:
            source = str(document["source"])
            content = str(document.get("content") or "")
            file_type = str(
                document.get("file_type") or Path(source).suffix.lstrip(".")
            ).lower()
            if file_type == "csv":
                texts = _chunk_csv(content, config.chunk_size)
            else:
                texts = _chunk_text(
                    content,
                    config.chunk_size,
                    config.chunk_overlap,
                )
            for chunk_number, text in enumerate(texts):
                self.chunks.append(
                    {
                        "chunk_id": f"{source}#{chunk_number}",
                        "source": source,
                        "text": text,
                    }
                )

        if self.chunks and config.enabled and config.top_k > 0:
            self._model = _get_embedding_model(DEFAULT_EMBEDDING_MODEL)
            vectors = np.ascontiguousarray(
                list(self._model.embed([chunk["text"] for chunk in self.chunks])),
                dtype=np.float32,
            )
            if vectors.ndim != 2 or vectors.shape[0] != len(self.chunks):
                raise ValueError("Embedding model returned an invalid vector matrix")
            faiss.normalize_L2(vectors)
            self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(vectors)

    def retrieve(self, query: str) -> list[dict[str, Any]]:
        if (
            not self.config.enabled
            or not query.strip()
            or self.config.top_k <= 0
            or self.index is None
            or self._model is None
        ):
            return []

        query_vectors = np.ascontiguousarray(
            list(self._model.embed([query])),
            dtype=np.float32,
        )
        if query_vectors.ndim != 2 or query_vectors.shape[0] == 0:
            return []
        faiss.normalize_L2(query_vectors)
        result_count = min(self.config.top_k, len(self.chunks))
        scores, indexes = self.index.search(query_vectors, result_count)
        min_similarity = (
            self.config.min_similarity
            if self.config.min_similarity is not None
            else self.config.score_threshold
        )
        results = []
        for score, index in zip(scores[0], indexes[0]):
            if index < 0 or float(score) < min_similarity:
                continue
            results.append(
                {
                    **self.chunks[int(index)],
                    "score": float(score),
                }
            )
        return results
