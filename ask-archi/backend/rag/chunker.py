from dataclasses import dataclass
import re
from typing import Any, Dict, List

from backend.knowledge.loader import RawDocument


@dataclass
class TextChunk:
    chunk_id: str
    doc_id: str
    chunk_index: int
    content: str
    metadata: Dict[str, Any]


def _split_by_headings(text: str) -> List[str]:
    """Split markdown text on H1-H3 headings while keeping heading attached to body."""
    parts = re.split(r"(?m)(?=^#{1,3}\s+)", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _sliding_window(text: str, chunk_size: int, overlap: int) -> List[str]:
    if len(text) <= chunk_size:
        return [text.strip()] if text.strip() else []

    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        if end < len(text):
            # Prefer breaking on paragraph, newline, sentence, or whitespace
            for sep in ("\n\n", "\n", ". ", " "):
                pos = text.rfind(sep, start + int(chunk_size * 0.5), end)
                if pos != -1:
                    end = pos + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def chunk_document(doc: RawDocument, chunk_size: int = 750, chunk_overlap: int = 140) -> List[TextChunk]:
    sections = _split_by_headings(doc.content)
    raw_chunks: List[str] = []

    buffer = ""
    for sec in sections:
        if len(sec) > chunk_size:
            if buffer:
                raw_chunks.append(buffer.strip())
                buffer = ""
            raw_chunks.extend(_sliding_window(sec, chunk_size, chunk_overlap))
        elif len(buffer) + len(sec) + 2 <= chunk_size:
            buffer = f"{buffer}\n\n{sec}".strip() if buffer else sec
        else:
            if buffer:
                raw_chunks.append(buffer.strip())
            buffer = sec
    if buffer:
        raw_chunks.append(buffer.strip())

    # Fallback if somehow empty
    if not raw_chunks and doc.content.strip():
        raw_chunks = [doc.content.strip()[:chunk_size]]

    result: List[TextChunk] = []
    for idx, content in enumerate(raw_chunks):
        meta = dict(doc.metadata)
        meta.setdefault("title", doc.title)
        meta.setdefault("file_path", doc.file_path)
        meta["doc_id"] = doc.doc_id
        meta["chunk_index"] = idx
        result.append(
            TextChunk(
                chunk_id=f"{doc.doc_id}::chunk-{idx}",
                doc_id=doc.doc_id,
                chunk_index=idx,
                content=content,
                metadata=meta,
            )
        )
    return result
