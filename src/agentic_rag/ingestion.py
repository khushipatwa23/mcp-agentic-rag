"""Loading source files into documents and splitting documents into chunks.

Markdown files are split on second-level headings (`## `), so a FAQ file becomes one
document per question. Long sections are then split by a recursive character chunker
that prefers paragraph, line and sentence boundaries and carries an overlap between
consecutive chunks.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from pathlib import Path

from .models import Chunk, Document

SUPPORTED_SUFFIXES = (".md", ".markdown", ".txt")
_SEPARATORS = ("\n\n", "\n", ". ", " ")


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------


def parse_markdown_sections(text: str, source: str, id_prefix: str) -> list[Document]:
    """Split markdown into one document per `## ` section.

    Text before the first `## ` heading becomes document `<prefix>-00`, unless it holds
    nothing but `# ` title lines. Headings inside fenced code blocks are ignored.
    """
    sections: list[tuple[str | None, list[str]]] = [(None, [])]
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
        if not in_fence and line.startswith("## "):
            sections.append((line[3:].strip(), []))
        else:
            sections[-1][1].append(line)

    documents: list[Document] = []
    for index, (title, lines) in enumerate(sections):
        if title is None:
            lines = [ln for ln in lines if not ln.startswith("# ")]
        body = "\n".join(lines).strip()
        if title is None and not body:
            continue
        full_text = f"{title}\n\n{body}".strip() if title else body
        documents.append(
            Document(
                id=f"{id_prefix}-{index:02d}",
                text=full_text,
                source=source,
                title=title,
            )
        )
    return documents


def load_file(path: Path, root: Path | None = None) -> list[Document]:
    """Load one file. Markdown is split into sections; plain text is one document."""
    text = path.read_text(encoding="utf-8")
    source = str(path.relative_to(root)) if root and path.is_relative_to(root) else str(path)
    if path.suffix.lower() in (".md", ".markdown"):
        return parse_markdown_sections(text, source=source, id_prefix=path.stem)
    if not text.strip():
        return []
    return [Document(id=path.stem, text=text.strip(), source=source, title=path.stem)]


def iter_source_files(paths: Iterable[Path]) -> list[Path]:
    """Expand directories into the supported files they contain, in a stable order."""
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(
                sorted(p for p in path.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES)
            )
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(f"No such file or directory: {path}")
    return files


def load_documents(paths: Iterable[Path], root: Path | None = None) -> list[Document]:
    documents: list[Document] = []
    for file in iter_source_files(paths):
        documents.extend(load_file(file, root=root))
    return documents


def document_from_web_page(url: str, markdown: str, title: str | None = None) -> Document:
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]
    return Document(
        id=f"web-{digest}",
        text=markdown.strip(),
        source=url,
        title=title or url,
        metadata={"origin": "web"},
    )


def document_from_text(text: str, source: str, title: str | None = None) -> Document:
    digest = hashlib.sha1(f"{source}\n{text}".encode()).hexdigest()[:12]
    return Document(id=f"text-{digest}", text=text.strip(), source=source, title=title)


# --------------------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------------------


def _split_recursive(text: str, size: int, separators: Sequence[str]) -> list[str]:
    """Split text into pieces no longer than `size`, keeping separators attached."""
    if len(text) <= size:
        return [text]
    for i, sep in enumerate(separators):
        if sep not in text:
            continue
        parts = text.split(sep)
        pieces: list[str] = []
        for j, part in enumerate(parts):
            piece = part + sep if j < len(parts) - 1 else part
            if not piece:
                continue
            if len(piece) <= size:
                pieces.append(piece)
            else:
                pieces.extend(_split_recursive(piece, size, separators[i + 1 :]))
        return pieces
    return [text[k : k + size] for k in range(0, len(text), size)]


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    """Split `text` into chunks of at most `chunk_size` characters.

    Consecutive chunks share up to `overlap` characters of whole pieces (paragraphs,
    lines, sentences or words), so a fact that straddles a boundary stays retrievable.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    pieces = _split_recursive(text, chunk_size, _SEPARATORS)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for piece in pieces:
        if current and current_len + len(piece) > chunk_size:
            chunks.append("".join(current).strip())
            tail: list[str] = []
            tail_len = 0
            for prev in reversed(current):
                if tail_len + len(prev) > overlap:
                    break
                tail.insert(0, prev)
                tail_len += len(prev)
            current, current_len = tail, tail_len
            while current and current_len + len(piece) > chunk_size:
                current_len -= len(current.pop(0))
        current.append(piece)
        current_len += len(piece)
    if current:
        chunks.append("".join(current).strip())
    return [c for c in chunks if c]


def chunk_documents(
    documents: Iterable[Document], chunk_size: int = 1000, overlap: int = 150
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in documents:
        for index, piece in enumerate(chunk_text(doc.text, chunk_size, overlap)):
            chunks.append(
                Chunk(
                    id=f"{doc.id}::{index}",
                    doc_id=doc.id,
                    text=piece,
                    source=doc.source,
                    title=doc.title,
                    chunk_index=index,
                    metadata=doc.metadata,
                )
            )
    return chunks
