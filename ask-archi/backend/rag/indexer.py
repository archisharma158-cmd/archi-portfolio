from typing import Dict

from backend.config.settings import Settings
from backend.knowledge.loader import load_all_documents
from backend.rag.chunker import chunk_document
from backend.rag.embeddings import EmbeddingEngine
from backend.rag.retriever import HybridRetriever
from backend.rag.vector_store import SQLVectorStore


class KnowledgeIndexer:
    """Incrementally indexes documents from data/ into the persistent vector store."""

    def __init__(
        self,
        settings: Settings,
        store: SQLVectorStore,
        embedder: EmbeddingEngine,
        retriever: HybridRetriever,
    ):
        self.settings = settings
        self.store = store
        self.embedder = embedder
        self.retriever = retriever

    def sync(self, force: bool = False) -> Dict[str, object]:
        docs = load_all_documents(self.settings.data_dir)
        manifest = self.store.existing_manifest()
        desired_backend = self.settings.resolved_embedding_provider()

        # Check if backend prefix changed (e.g., user just added GEMINI_API_KEY)
        def _matches_backend(stored_backend: str) -> bool:
            if desired_backend == "gemini":
                return stored_backend.startswith("gemini:")
            if desired_backend == "openai":
                return stored_backend.startswith("openai:")
            if desired_backend == "sentence_transformers":
                return stored_backend.startswith("sentence_transformers:")
            return stored_backend == "tfidf_local"

        seen_ids = set()
        indexed = 0
        skipped = 0
        total_chunks = 0
        active_backend = self.store.dominant_backend()

        for doc in docs:
            seen_ids.add(doc.doc_id)
            prev = manifest.get(doc.doc_id)
            if not force and prev is not None and prev[0] == doc.file_hash and _matches_backend(prev[1]):
                skipped += 1
                continue

            chunks = chunk_document(
                doc,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )
            texts = [
                f"Title: {doc.title}\nCategory: {doc.metadata.get('category', 'general')}\n"
                f"Project: {doc.metadata.get('project') or 'N/A'}\n\n{c.content}"
                for c in chunks
            ]
            vectors, backend_used = self.embedder.embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")
            active_backend = backend_used

            self.store.upsert_document(
                doc_id=doc.doc_id,
                file_path=doc.file_path,
                file_hash=doc.file_hash,
                title=doc.title,
                category=str(doc.metadata.get("category") or "general"),
                project=doc.metadata.get("project"),
                source=str(doc.metadata.get("source") or doc.file_path),
                chunks=chunks,
                vectors=vectors,
                embedding_backend=backend_used,
            )
            indexed += 1
            total_chunks += len(chunks)

        # Remove documents deleted from disk
        removed = 0
        for stale_id in set(manifest.keys()) - seen_ids:
            self.store.delete_document(stale_id)
            removed += 1

        self.store.load_cache()
        self.retriever.invalidate_bm25()

        return {
            "documents_total": len(docs),
            "documents_indexed": indexed,
            "documents_skipped": skipped,
            "documents_removed": removed,
            "chunks_added": total_chunks,
            "chunks_total": self.store.count_chunks(),
            "embedding_backend": self.store.dominant_backend() or active_backend,
            "embedding_warning": self.embedder.last_error,
        }
