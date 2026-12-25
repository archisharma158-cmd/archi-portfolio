from fastapi import APIRouter, Request

from backend.api.services import AppServices

router = APIRouter(tags=["health"])


@router.get("/api/health")
def health_check(request: Request):
    services: AppServices = request.app.state.services
    s = services.settings
    llm_configured = s.active_llm_key_configured()
    emb_backend = services.store.dominant_backend()

    warnings = []
    if not llm_configured:
        warnings.append(
            f"LLM provider '{s.llm_provider}' has no API key configured. "
            "RAG retrieval works, while generative answers require setting GEMINI_API_KEY (or LLM_PROVIDER=ollama)."
        )
    if emb_backend == "tfidf_local":
        warnings.append(
            "Using local lightweight TF-IDF hashed embeddings (no neural embedding API key detected). "
            "Set GEMINI_API_KEY to upgrade to Gemini neural embeddings."
        )
    if services.embedder.last_error:
        warnings.append(services.embedder.last_error)

    return {
        "status": "ok" if llm_configured else "degraded",
        "app": s.app_name,
        "version": s.app_version,
        "llm": {
            "provider": s.llm_provider,
            "model": s.active_llm_model(),
            "configured": llm_configured,
        },
        "rag": {
            "documents_indexed": services.store.count_documents(),
            "chunks_indexed": services.store.count_chunks(),
            "embedding_backend": emb_backend,
            "database_scheme": s.database_url.split("://", 1)[0],
        },
        "admin_ingest_enabled": bool(s.admin_api_key.strip()),
        "warnings": warnings,
    }
