import base64
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from backend.knowledge.db import IndexedDocument, VectorChunk, get_session
from backend.rag.chunker import TextChunk


def encode_vector(vec: np.ndarray) -> str:
    return base64.b64encode(np.asarray(vec, dtype=np.float32).tobytes()).decode("ascii")


def decode_vector(b64: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(b64.encode("ascii")), dtype=np.float32)


@dataclass
class StoredChunk:
    chunk_id: str
    doc_id: str
    content: str
    metadata: Dict[str, Any]
    vector: np.ndarray
    embedding_backend: str


class SQLVectorStore:
    """Persistent vector store backed by SQLAlchemy (SQLite locally, PostgreSQL in production).

    Caches decoded vectors in memory for fast exact cosine similarity search without extra daemons.
    """

    def __init__(self):
        self._cache: List[StoredChunk] = []
        self._loaded = False

    def load_cache(self) -> None:
        db = get_session()
        try:
            rows = db.query(VectorChunk).all()
            self._cache = [
                StoredChunk(
                    chunk_id=r.chunk_id,
                    doc_id=r.doc_id,
                    content=r.content,
                    metadata=json.loads(r.metadata_json),
                    vector=decode_vector(r.embedding_b64),
                    embedding_backend=r.embedding_backend,
                )
                for r in rows
            ]
            self._loaded = True
        finally:
            db.close()

    def get_all(self) -> List[StoredChunk]:
        if not self._loaded:
            self.load_cache()
        return self._cache

    def count_chunks(self) -> int:
        return len(self.get_all())

    def count_documents(self) -> int:
        db = get_session()
        try:
            return db.query(IndexedDocument).count()
        finally:
            db.close()

    def existing_manifest(self) -> Dict[str, tuple[str, str]]:
        """Returns {doc_id: (file_hash, embedding_backend)}."""
        db = get_session()
        try:
            rows = db.query(IndexedDocument.doc_id, IndexedDocument.file_hash, IndexedDocument.embedding_backend).all()
            return {r[0]: (r[1], r[2]) for r in rows}
        finally:
            db.close()

    def upsert_document(
        self,
        doc_id: str,
        file_path: str,
        file_hash: str,
        title: str,
        category: str,
        project: Optional[str],
        source: str,
        chunks: List[TextChunk],
        vectors: List[np.ndarray],
        embedding_backend: str,
    ) -> None:
        db = get_session()
        try:
            existing = db.get(IndexedDocument, doc_id)
            if existing is not None:
                db.delete(existing)
                db.flush()

            doc_row = IndexedDocument(
                doc_id=doc_id,
                file_path=file_path,
                file_hash=file_hash,
                embedding_backend=embedding_backend,
                title=title,
                category=category,
                project=project,
                source=source,
                chunk_count=len(chunks),
            )
            db.add(doc_row)
            db.flush()

            for chunk, vec in zip(chunks, vectors):
                db.add(
                    VectorChunk(
                        chunk_id=chunk.chunk_id,
                        doc_id=doc_id,
                        chunk_index=chunk.chunk_index,
                        content=chunk.content,
                        metadata_json=json.dumps(chunk.metadata, ensure_ascii=False),
                        embedding_b64=encode_vector(vec),
                        embedding_dim=int(vec.shape[0]),
                        embedding_backend=embedding_backend,
                    )
                )
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()
        self._loaded = False

    def delete_document(self, doc_id: str) -> None:
        db = get_session()
        try:
            row = db.get(IndexedDocument, doc_id)
            if row is not None:
                db.delete(row)
                db.commit()
        finally:
            db.close()
        self._loaded = False

    def search_vectors(
        self,
        query_vector: np.ndarray,
        top_k: int = 8,
        category: Optional[str] = None,
        project: Optional[str] = None,
        embedding_backend: Optional[str] = None,
    ) -> List[tuple[StoredChunk, float]]:
        items = self.get_all()
        if not items:
            return []

        qvec = np.asarray(query_vector, dtype=np.float32)
        qnorm = float(np.linalg.norm(qvec))
        if qnorm > 0:
            qvec = qvec / qnorm

        scored: List[tuple[StoredChunk, float]] = []
        cat_l = category.lower().strip() if category else None
        proj_l = project.lower().strip() if project else None

        for item in items:
            if embedding_backend and item.embedding_backend != embedding_backend:
                continue
            if item.vector.shape[0] != qvec.shape[0]:
                continue
            if cat_l and str(item.metadata.get("category", "")).lower() != cat_l:
                continue
            if proj_l and proj_l not in str(item.metadata.get("project", "")).lower() and proj_l not in str(item.metadata.get("title", "")).lower():
                continue
            sim = float(np.dot(qvec, item.vector))
            scored.append((item, max(0.0, sim)))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def dominant_backend(self) -> str:
        items = self.get_all()
        if not items:
            return "none"
        counts: Dict[str, int] = {}
        for item in items:
            counts[item.embedding_backend] = counts.get(item.embedding_backend, 0) + 1
        return max(counts, key=counts.get)
