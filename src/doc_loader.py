"""Load supported reference documents into a consistent structure."""

import csv
from pathlib import Path
from typing import Any


SUPPORTED_EXTENSIONS = {".pdf", ".csv", ".txt", ".md"}
MAX_DOCUMENT_EXCERPT_CHARS = 8000


def _read_document(path: Path) -> dict[str, Any]:
    extension = path.suffix.lower()
    file_type = extension[1:]
    metadata: dict[str, Any] = {}

    if extension == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = [
            {"page_number": page_number, "content": page.extract_text() or ""}
            for page_number, page in enumerate(reader.pages, start=1)
        ]
        metadata = {"page_count": len(pages), "pages": pages}
        content = "\n\n".join(page["content"] for page in pages)
    elif extension == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            columns = reader.fieldnames or []
            rows = list(reader)
        metadata = {"columns": columns, "row_count": len(rows)}
        content = path.read_text(encoding="utf-8-sig")
    else:
        content = path.read_text(encoding="utf-8-sig")

    return {
        "source": path.name,
        "file_type": file_type,
        "content": content,
        "metadata": metadata,
    }


def load_documents(folder_path: str | Path) -> list[dict[str, Any]]:
    """Load every supported file in a folder, ordered by filename."""
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Document folder does not exist: {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"Document path is not a folder: {folder}")

    return [
        _read_document(path)
        for path in sorted(folder.iterdir(), key=lambda item: item.name.lower())
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]


def build_document_excerpts(
    documents: list[dict[str, Any]],
    max_chars: int = MAX_DOCUMENT_EXCERPT_CHARS,
) -> list[dict[str, Any]]:
    """Return bounded, balanced evidence excerpts for LLM context."""
    if max_chars < 1:
        raise ValueError("max_chars must be at least 1")

    excerpts = []
    for document in documents:
        content = document["content"]
        truncated = len(content) > max_chars
        if truncated:
            first_half = max_chars // 2
            last_half = max_chars - first_half
            content = (
                content[:first_half]
                + "\n[...middle of document omitted...]\n"
                + content[-last_half:]
            )
        excerpts.append(
            {
                "source": document["source"],
                "file_type": document["file_type"],
                "truncated": truncated,
                "text": content,
            }
        )
    return excerpts


def summarize_folder_inventory(folder_path: str | Path) -> list[dict[str, Any]]:
    """Return compact per-file details suitable for prompt context."""
    folder = Path(folder_path)
    documents = load_documents(folder)
    inventory = []

    for document in documents:
        path = folder / document["source"]
        record: dict[str, Any] = {
            "filename": document["source"],
            "file_type": document["file_type"],
            "size_bytes": path.stat().st_size,
        }
        if document["file_type"] == "csv":
            record["headers"] = document["metadata"]["columns"]
            record["row_count"] = document["metadata"]["row_count"]
        else:
            record["snippet"] = " ".join(document["content"].split())[:160]
        inventory.append(record)

    return inventory


load_documents_from_folder = load_documents
