import hmac
from typing import Optional

from fastapi import APIRouter, File, Header, HTTPException, Request, UploadFile

from backend.api.rate_limit import limiter
from backend.api.schemas import KnowledgeSearchRequest
from backend.api.services import AppServices
from backend.config.settings import get_settings
from backend.knowledge.loader import ALLOWED_EXTENSIONS, safe_resolve_upload_path

router = APIRouter(tags=["knowledge"])


def _verify_admin_key(x_admin_key: Optional[str], expected_key: str) -> None:
    if not expected_key.strip():
        raise HTTPException(
            status_code=503,
            detail="Admin ingestion is disabled because ADMIN_API_KEY is not configured on the backend.",
        )
    if not x_admin_key or not hmac.compare_digest(x_admin_key.strip(), expected_key.strip()):
        raise HTTPException(status_code=401, detail="Invalid or missing X-Admin-Key header.")


@router.post("/api/knowledge/search")
@limiter.limit(lambda: get_settings().rate_limit_search)
def search_knowledge(payload: KnowledgeSearchRequest, request: Request):
    services: AppServices = request.app.state.services
    results, confidence = services.retriever.retrieve(
        query=payload.query,
        top_k=payload.top_k,
        category=payload.category,
        project=payload.project,
    )
    return {
        "query": payload.query,
        "confidence": confidence,
        "count": len(results),
        "results": [r.to_source_dict() for r in results],
    }


@router.post("/api/knowledge/ingest")
@limiter.limit(lambda: get_settings().rate_limit_admin)
async def ingest_knowledge(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    force: bool = False,
    x_admin_key: Optional[str] = Header(default=None, alias="X-Admin-Key"),
):
    """Admin-protected endpoint to upload a PDF/MD/TXT/JSON file and/or trigger re-indexing."""
    services: AppServices = request.app.state.services
    _verify_admin_key(x_admin_key, services.settings.admin_api_key)

    saved_filename = None
    if file is not None and file.filename:
        target = safe_resolve_upload_path(services.settings.upload_dir, file.filename)
        if target is None:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported or invalid filename. Allowed extensions: {sorted(ALLOWED_EXTENSIONS)}",
            )
        max_bytes = services.settings.max_upload_mb * 1024 * 1024
        content = await file.read(max_bytes + 1)
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds maximum size of {services.settings.max_upload_mb} MB.",
            )
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        target.write_bytes(content)
        saved_filename = target.name

    stats = services.indexer.sync(force=force)
    return {
        "status": "indexed",
        "uploaded_file": saved_filename,
        "stats": stats,
    }
