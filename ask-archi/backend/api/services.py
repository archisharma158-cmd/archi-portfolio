from dataclasses import dataclass

from backend.config.settings import Settings
from backend.rag.embeddings import EmbeddingEngine
from backend.rag.indexer import KnowledgeIndexer
from backend.rag.retriever import HybridRetriever
from backend.rag.vector_store import SQLVectorStore


@dataclass
class AppServices:
    settings: Settings
    store: SQLVectorStore
    embedder: EmbeddingEngine
    retriever: HybridRetriever
    indexer: KnowledgeIndexer
