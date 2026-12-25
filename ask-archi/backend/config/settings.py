from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[2]  # ask-archi/
BACKEND_DIR = BASE_DIR / "backend"
DATA_DIR = BASE_DIR / "data"
STORAGE_DIR = BACKEND_DIR / "storage"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # App metadata
    app_name: str = "Ask Archi API"
    app_version: str = "1.0.0"
    environment: str = "development"
    debug: bool = False

    # Server & CORS
    host: str = "127.0.0.1"
    port: int = 8000
    allowed_origins: str = (
        "null,http://localhost:3000,http://127.0.0.1:3000,"
        "http://localhost:5500,http://127.0.0.1:5500,"
        "http://localhost:8080,http://127.0.0.1:8080,"
        "https://archisharma158-cmd.github.io"
    )

    # Database (SQLite local default; swap to postgresql+psycopg://... for prod)
    database_url: str = f"sqlite:///{(STORAGE_DIR / 'ask_archi.db').as_posix()}"

    # Data & storage paths
    data_dir: Path = DATA_DIR
    upload_dir: Path = DATA_DIR / "documents"

    # LLM Provider (provider-independent; Gemini is initial default)
    # Supported: gemini | openai | openrouter | ollama
    llm_provider: str = "gemini"
    llm_timeout_seconds: float = 35.0
    llm_max_output_tokens: int = 1200
    llm_temperature: float = 0.25

    # Gemini API
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-001"

    # OpenAI (optional)
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    # OpenRouter (optional)
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "google/gemini-2.5-flash"
    openrouter_site_url: str = ""
    openrouter_app_name: str = "Ask Archi"

    # Ollama local (optional free local LLM)
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "llama3.2"

    # Embeddings: auto | gemini | openai | sentence_transformers | tfidf_local
    embedding_provider: str = "auto"
    local_embedding_model: str = "all-MiniLM-L6-v2"

    # RAG tuning
    chunk_size: int = 750
    chunk_overlap: int = 140
    retrieval_top_k: int = 6
    confidence_high_threshold: float = 0.56
    confidence_medium_threshold: float = 0.34
    confidence_min_threshold: float = 0.16

    # Security & Rate Limiting
    admin_api_key: str = ""
    rate_limit_chat: str = "20/minute"
    rate_limit_search: str = "40/minute"
    rate_limit_voice: str = "15/minute"
    rate_limit_admin: str = "10/minute"
    max_message_chars: int = 2000
    max_history_messages: int = 16
    max_upload_mb: int = 10

    # Voice transcription (optional server-side fallback; browser Web Speech API works free)
    # Supported: none | openai | gemini
    transcription_provider: str = "auto"

    def cors_origins_list(self) -> List[str]:
        origins = [o.strip() for o in self.allowed_origins.split(",") if o.strip()]
        return origins or ["http://localhost:5173"]

    def active_llm_key_configured(self) -> bool:
        provider = self.llm_provider.lower().strip()
        if provider == "gemini":
            return bool(self.gemini_api_key.strip())
        if provider == "openai":
            return bool(self.openai_api_key.strip())
        if provider == "openrouter":
            return bool(self.openrouter_api_key.strip())
        if provider == "ollama":
            return True  # Local daemon requires no API key
        return False

    def active_llm_model(self) -> str:
        provider = self.llm_provider.lower().strip()
        if provider == "gemini":
            return self.gemini_model
        if provider == "openai":
            return self.openai_model
        if provider == "openrouter":
            return self.openrouter_model
        if provider == "ollama":
            return self.ollama_model
        return "unknown"

    def resolved_embedding_provider(self) -> str:
        pref = self.embedding_provider.lower().strip()
        if pref == "auto":
            if self.gemini_api_key.strip():
                return "gemini"
            if self.openai_api_key.strip():
                return "openai"
            return "tfidf_local"
        return pref


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    return Settings()
