from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from rank_bm25 import BM25Okapi

from backend.config.settings import Settings
from backend.knowledge.loader import load_projects_catalog
from backend.rag.embeddings import EmbeddingEngine, local_hashed_embed, tokenize
from backend.rag.vector_store import SQLVectorStore, StoredChunk


@dataclass
class RetrievedResult:
    ref_id: str
    chunk_id: str
    doc_id: str
    content: str
    score: float
    vector_score: float
    lexical_score: float
    metadata: Dict[str, Any]

    def to_source_dict(self) -> Dict[str, Any]:
        return {
            "ref_id": self.ref_id,
            "chunk_id": self.chunk_id,
            "title": self.metadata.get("title") or self.doc_id,
            "category": self.metadata.get("category") or "general",
            "project": self.metadata.get("project"),
            "role_type": self.metadata.get("role_type") or "unspecified",
            "date": self.metadata.get("date") or "",
            "source": self.metadata.get("source") or self.metadata.get("file_path") or "local",
            "score": round(self.score, 3),
            "snippet": self.content[:260].replace("\n", " ").strip() + ("..." if len(self.content) > 260 else ""),
            "links": self.metadata.get("links") or {},
        }


class HybridRetriever:
    """Combines dense cosine similarity with BM25 lexical matching and confidence scoring."""

    def __init__(self, settings: Settings, store: SQLVectorStore, embedder: EmbeddingEngine):
        self.settings = settings
        self.store = store
        self.embedder = embedder
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_docs: List[StoredChunk] = []

    def invalidate_bm25(self) -> None:
        self._bm25 = None
        self._bm25_docs = []

    def _ensure_bm25(self) -> tuple[Optional[BM25Okapi], List[StoredChunk]]:
        items = self.store.get_all()
        if not items:
            return None, []
        if self._bm25 is None or len(self._bm25_docs) != len(items):
            corpus = [
                tokenize(
                    f"{c.metadata.get('title', '')} {c.metadata.get('project', '')} "
                    f"{' '.join(str(t) for t in (c.metadata.get('technologies') or []))} "
                    f"{' '.join(str(t) for t in (c.metadata.get('tags') or []))} {c.content}"
                )
                for c in items
            ]
            self._bm25 = BM25Okapi(corpus)
            self._bm25_docs = list(items)
        return self._bm25, self._bm25_docs

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        category: Optional[str] = None,
        project: Optional[str] = None,
    ) -> tuple[List[RetrievedResult], str]:
        k = top_k or self.settings.retrieval_top_k
        items = self.store.get_all()
        if not items or not query.strip():
            return [], "insufficient"

        # Match query embedding backend to the stored index backend to guarantee vector dimension compatibility
        index_backend = self.store.dominant_backend()
        if index_backend == "tfidf_local":
            qvec = local_hashed_embed([query])[0]
            q_backend = "tfidf_local"
        else:
            vecs, q_backend = self.embedder.embed_texts([query], task_type="RETRIEVAL_QUERY")
            qvec = vecs[0]

        vec_hits = self.store.search_vectors(
            query_vector=qvec,
            top_k=max(k * 3, 18),
            category=category,
            project=project,
            embedding_backend=q_backend if q_backend == index_backend else index_backend,
        )
        vec_scores: Dict[str, float] = {chunk.chunk_id: score for chunk, score in vec_hits}

        bm25, bm25_docs = self._ensure_bm25()
        lex_scores: Dict[str, float] = {}
        if bm25 is not None:
            q_tokens = tokenize(query)
            unique_q = set(q_tokens)
            if unique_q:
                raw_scores = bm25.get_scores(q_tokens)
                max_lex = float(max(raw_scores)) if len(raw_scores) else 0.0
                if max_lex > 0:
                    for doc, s in zip(bm25_docs, raw_scores):
                        if s <= 0:
                            continue
                        if category and str(doc.metadata.get("category", "")).lower() != category.lower().strip():
                            continue
                        if project and project.lower().strip() not in str(doc.metadata.get("project", "")).lower() and project.lower().strip() not in str(doc.metadata.get("title", "")).lower():
                            continue
                        doc_tokens = set(
                            tokenize(
                                f"{doc.metadata.get('title', '')} {doc.metadata.get('project', '')} "
                                f"{' '.join(str(t) for t in (doc.metadata.get('technologies') or []))} "
                                f"{' '.join(str(t) for t in (doc.metadata.get('tags') or []))} {doc.content}"
                            )
                        )
                        coverage = len(unique_q & doc_tokens) / len(unique_q)
                        # Require meaningful query-token coverage so a single accidental word doesn't inflate confidence
                        base_norm = min(1.0, float(s) / max(max_lex, 4.0))
                        coverage_factor = coverage ** 0.75
                        lex_scores[doc.chunk_id] = base_norm * coverage_factor

        # Candidate union
        by_id = {c.chunk_id: c for c in items}
        candidate_ids = set(vec_scores.keys()) | set(lex_scores.keys())

        # Weight neural embeddings higher than TF-IDF fallback
        is_neural = index_backend != "tfidf_local"
        w_vec = 0.68 if is_neural else 0.35
        w_lex = 1.0 - w_vec

        q_lower = query.lower()
        scored_items: List[RetrievedResult] = []
        for cid in candidate_ids:
            chunk = by_id.get(cid)
            if chunk is None:
                continue
            vs = vec_scores.get(cid, 0.0)
            ls = lex_scores.get(cid, 0.0)
            combined = w_vec * vs + w_lex * ls

            # Gentle title/project exact mention boost
            proj_name = str(chunk.metadata.get("project") or "").lower()
            title_name = str(chunk.metadata.get("title") or "").lower()
            if proj_name and proj_name in q_lower:
                combined = min(1.0, combined + 0.14)
            elif title_name and title_name in q_lower:
                combined = min(1.0, combined + 0.10)

            scored_items.append(
                RetrievedResult(
                    ref_id="",
                    chunk_id=cid,
                    doc_id=chunk.doc_id,
                    content=chunk.content,
                    score=combined,
                    vector_score=vs,
                    lexical_score=ls,
                    metadata=chunk.metadata,
                )
            )

        scored_items.sort(key=lambda r: r.score, reverse=True)
        # Filter noise below minimum threshold
        filtered = [r for r in scored_items if r.score >= self.settings.confidence_min_threshold][:k]

        for idx, res in enumerate(filtered, start=1):
            res.ref_id = f"S{idx}"

        confidence = self._compute_confidence(filtered)
        return filtered, confidence

    def _compute_confidence(self, results: List[RetrievedResult]) -> str:
        if not results:
            return "insufficient"
        top = results[0].score
        # Extra caution: if neither neural vector similarity nor meaningful lexical overlap is strong
        if top >= self.settings.confidence_high_threshold:
            return "high"
        if top >= self.settings.confidence_medium_threshold:
            return "medium"
        if top >= self.settings.confidence_min_threshold:
            return "low"
        return "insufficient"

    def match_projects(self, query: str, results: List[RetrievedResult], limit: int = 3) -> List[Dict[str, Any]]:
        catalog = load_projects_catalog(self.settings.data_dir)
        if not catalog:
            return []

        q_lower = query.lower()
        cited_projects = {
            str(r.metadata.get("project") or "").lower()
            for r in results
            if r.metadata.get("project")
        }
        cited_projects.update(
            str(r.metadata.get("title") or "").lower()
            for r in results
            if r.metadata.get("category") in {"project", "research"}
        )

        broad_intent = any(
            kw in q_lower
            for kw in ("project", "built", "build", "portfolio", "recruiter", "strongest", "work", "resume", "experience")
        )

        ranked: List[tuple[int, Dict[str, Any]]] = []
        for proj in catalog:
            name_l = str(proj.get("name", "")).lower()
            pid_l = str(proj.get("id", "")).lower()
            score = 0
            if name_l and name_l in q_lower:
                score += 10
            elif any(tok in q_lower for tok in name_l.split(":")[0].split() if len(tok) >= 4):
                score += 4
            if pid_l and pid_l in q_lower:
                score += 8
            if name_l in cited_projects:
                score += 5
            for tech in proj.get("technologies") or []:
                if str(tech).lower() in q_lower and len(str(tech)) >= 3:
                    score += 2
            if broad_intent and proj.get("tier") == "featured":
                score += 2
            if score > 0:
                ranked.append((score, proj))

        ranked.sort(key=lambda x: x[0], reverse=True)
        return [p for _, p in ranked[:limit]]
