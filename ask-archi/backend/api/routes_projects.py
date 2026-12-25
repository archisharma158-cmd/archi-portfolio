from typing import Optional

from fastapi import APIRouter, Query, Request

from backend.api.services import AppServices
from backend.knowledge.loader import load_projects_catalog

router = APIRouter(tags=["projects"])


@router.get("/api/projects")
def list_projects(
    request: Request,
    category: Optional[str] = Query(default=None, max_length=64),
    tier: Optional[str] = Query(default=None, max_length=32),
):
    services: AppServices = request.app.state.services
    projects = load_projects_catalog(services.settings.data_dir)
    if category:
        cat_l = category.lower().strip()
        projects = [p for p in projects if str(p.get("category", "")).lower() == cat_l]
    if tier:
        tier_l = tier.lower().strip()
        projects = [p for p in projects if str(p.get("tier", "")).lower() == tier_l]
    return {"count": len(projects), "projects": projects}
