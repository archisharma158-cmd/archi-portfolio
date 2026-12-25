import hashlib
import math
import re
from typing import List, Optional

import httpx
import numpy as np

from backend.config.settings import Settings

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "did", "do",
    "does", "for", "from", "had", "has", "have", "her", "hers", "his", "how",
    "i", "in", "into", "is", "it", "its", "me", "my", "of", "on", "or", "our",
    "she", "so", "that", "the", "their", "them", "then", "there", "these", "they",
    "this", "to", "us", "was", "we", "were", "what", "when", "where", "which",
    "who", "why", "will", "with", "would", "you", "your", "about", "tell",
}

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#.-]*", re.I)


def tokenize(text: str, drop_stopwords: bool = True) -> List[str]:
    tokens = [t.lower().strip(".-") for t in TOKEN_RE.findall(text)]
    tokens = [t for t in tokens if t]
    if drop_stopwords:
        filtered = [t for t in tokens if t not in _STOPWORDS]
        return filtered or tokens
    return tokens


def _hash_bucket(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little")
    idx = val % dim
    sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
    return idx, sign


def local_hashed_embed(texts: List[str], dim: int = 512) -> List[np.ndarray]:
    """Deterministic lightweight local vector embedding (word unigrams, bigrams, char 3-5 grams).

    Needs zero downloads or API keys, runs instantly on CPU/Python 3.13, and preserves
    subword + phrase similarity as a graceful fallback when neural API embeddings are unavailable.
    """
    vectors: List[np.ndarray] = []
    for text in texts:
        vec = np.zeros(dim, dtype=np.float32)
        words = tokenize(text, drop_stopwords=True)
        counts: dict[str, float] = {}
        for w in words:
            counts[f"w:{w}"] = counts.get(f"w:{w}", 0.0) + 1.0
            if len(w) >= 4:
                for n in (3, 4):
                    for i in range(len(w) - n + 1):
                        g = f"c{n}:{w[i:i+n]}"
                        counts[g] = counts.get(g, 0.0) + 0.35
        for i in range(len(words) - 1):
            bg = f"b:{words[i]}_{words[i+1]}"
            counts[bg] = counts.get(bg, 0.0) + 0.85

        for feat, cnt in counts.items():
            idx, sign = _hash_bucket(feat, dim)
            vec[idx] += sign * (1.0 + math.log(cnt))

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        vectors.append(vec)
    return vectors


class EmbeddingEngine:
    """Provider-independent embedding wrapper: Gemini, OpenAI, sentence-transformers, or local fallback."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.requested_backend = settings.resolved_embedding_provider()
        self.active_backend = self.requested_backend
        self.last_error: Optional[str] = None
        self._st_model = None

    def _get_st_model(self):
        if self._st_model is None:
            from sentence_transformers import SentenceTransformer

            self._st_model = SentenceTransformer(self.settings.local_embedding_model)
        return self._st_model

    def embed_texts(self, texts: List[str], task_type: str = "RETRIEVAL_DOCUMENT") -> tuple[List[np.ndarray], str]:
        if not texts:
            return [], self.active_backend

        backend = self.requested_backend
        try:
            if backend == "gemini" and self.settings.gemini_api_key.strip():
                vecs = self._embed_gemini(texts, task_type=task_type)
                self.active_backend = f"gemini:{self.settings.gemini_embedding_model}"
                self.last_error = None
                return vecs, self.active_backend

            if backend == "openai" and self.settings.openai_api_key.strip():
                vecs = self._embed_openai(texts)
                self.active_backend = f"openai:{self.settings.openai_embedding_model}"
                self.last_error = None
                return vecs, self.active_backend

            if backend == "sentence_transformers":
                model = self._get_st_model()
                arr = model.encode(texts, normalize_embeddings=True)
                self.active_backend = f"sentence_transformers:{self.settings.local_embedding_model}"
                self.last_error = None
                return [np.asarray(v, dtype=np.float32) for v in arr], self.active_backend

        except Exception as exc:
            self.last_error = f"{backend} embeddings unavailable ({type(exc).__name__}); using local hashed fallback."

        self.active_backend = "tfidf_local"
        return local_hashed_embed(texts), self.active_backend

    def _embed_gemini(self, texts: List[str], task_type: str = "RETRIEVAL_DOCUMENT") -> List[np.ndarray]:
        model = self.settings.gemini_embedding_model.strip()
        if not model.startswith("models/"):
            model_path = f"models/{model}"
        else:
            model_path = model
        url = f"https://generativelanguage.googleapis.com/v1beta/{model_path}:batchEmbedContents"
        headers = {
            "x-goog-api-key": self.settings.gemini_api_key.strip(),
            "Content-Type": "application/json",
        }
        vectors: List[np.ndarray] = []
        batch_size = 50
        with httpx.Client(timeout=min(self.settings.llm_timeout_seconds, 25.0)) as client:
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                payload = {
                    "requests": [
                        {
                            "model": model_path,
                            "content": {"parts": [{"text": t[:6000]}]},
                            "taskType": task_type,
                        }
                        for t in batch
                    ]
                }
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
                for emb in data.get("embeddings", []):
                    arr = np.asarray(emb["values"], dtype=np.float32)
                    norm = float(np.linalg.norm(arr))
                    if norm > 0:
                        arr /= norm
                    vectors.append(arr)
        if len(vectors) != len(texts):
            raise ValueError("Gemini batchEmbedContents returned mismatched vector count")
        return vectors

    def _embed_openai(self, texts: List[str]) -> List[np.ndarray]:
        url = f"{self.settings.openai_base_url.rstrip('/')}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.settings.openai_api_key.strip()}",
            "Content-Type": "application/json",
        }
        payload = {"model": self.settings.openai_embedding_model, "input": [t[:6000] for t in texts]}
        with httpx.Client(timeout=min(self.settings.llm_timeout_seconds, 25.0)) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        items = sorted(data.get("data", []), key=lambda x: x["index"])
        vectors: List[np.ndarray] = []
        for item in items:
            arr = np.asarray(item["embedding"], dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            if norm > 0:
                arr /= norm
            vectors.append(arr)
        return vectors
