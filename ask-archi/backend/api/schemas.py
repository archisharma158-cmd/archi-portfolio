from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

ChatMode = Literal["general", "recruiter", "technical", "research"]


class HistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    mode: ChatMode = "general"
    conversation_id: Optional[str] = Field(default=None, max_length=64)
    history: Optional[List[HistoryItem]] = Field(default=None, max_length=24)
    stream: bool = True


class KnowledgeSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=6, ge=1, le=20)
    category: Optional[str] = Field(default=None, max_length=64)
    project: Optional[str] = Field(default=None, max_length=160)


class ConversationResetRequest(BaseModel):
    conversation_id: Optional[str] = Field(default=None, max_length=64)
    delete_all: bool = False


class SourceOut(BaseModel):
    ref_id: str
    chunk_id: str
    title: str
    category: str
    project: Optional[str] = None
    role_type: str
    date: str
    source: str
    score: float
    snippet: str
    links: Dict[str, Any] = {}
