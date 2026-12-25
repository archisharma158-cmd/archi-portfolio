from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from backend.api import (
    routes_chat,
    routes_health,
    routes_knowledge,
    routes_projects,
    routes_voice,
)
from backend.api.rate_limit import limiter
from backend.api.services import AppServices
from backend.config.settings import get_settings
from backend.knowledge.db import init_engine
from backend.rag.embeddings import EmbeddingEngine
from backend.rag.indexer import KnowledgeIndexer
from backend.rag.retriever import HybridRetriever
from backend.rag.vector_store import SQLVectorStore


def create_app() -> FastAPI:
    settings = get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        init_engine(settings.database_url)
        store = SQLVectorStore()
        embedder = EmbeddingEngine(settings)
        retriever = HybridRetriever(settings, store, embedder)
        indexer = KnowledgeIndexer(settings, store, embedder, retriever)
        stats = indexer.sync(force=False)
        print(f"[Ask Archi] Knowledge base synced: {stats}")
        app.state.services = AppServices(
            settings=settings,
            store=store,
            embedder=embedder,
            retriever=retriever,
            indexer=indexer,
        )
        yield

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Isolated RAG-powered personal AI assistant backend for Archi Sharma.",
        lifespan=lifespan,
    )

    # Rate limiting
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    # CORS allowlist
        app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list(),
        allow_origin_regex=r"https://.*\.vercel\.app",
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Security headers
    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

    @app.exception_handler(Exception)
    async def global_exception_handler(_request: Request, _exc: Exception):
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error. Check backend logs for details."},
        )

    # Register routes
    app.include_router(routes_health.router)
    app.include_router(routes_chat.router)
    app.include_router(routes_knowledge.router)
    app.include_router(routes_projects.router)
    app.include_router(routes_voice.router)

    @app.get("/")
    def root():
        return {
            "service": settings.app_name,
            "version": settings.app_version,
            "docs": "/docs",
            "health": "/api/health",
        }

    return app


app = create_app()
