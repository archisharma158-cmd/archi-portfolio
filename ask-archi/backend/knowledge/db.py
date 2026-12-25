import datetime as dt
import json
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    Column,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    event,
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

from backend.config.settings import STORAGE_DIR, get_settings

Base = declarative_base()


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class Conversation(Base):
    __tablename__ = "conversations"

    id = Column(String(64), primary_key=True)
    title = Column(String(160), nullable=False, default="New conversation")
    mode = Column(String(32), nullable=False, default="general")
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False)

    messages = relationship(
        "Message",
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="Message.created_at",
    )


class Message(Base):
    __tablename__ = "messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    conversation_id = Column(String(64), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True)
    role = Column(String(16), nullable=False)  # "user" | "assistant"
    content = Column(Text, nullable=False)
    mode = Column(String(32), nullable=True)
    confidence = Column(String(24), nullable=True)
    sources_json = Column(Text, nullable=True)
    follow_ups_json = Column(Text, nullable=True)
    projects_json = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    conversation = relationship("Conversation", back_populates="messages")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "role": self.role,
            "content": self.content,
            "mode": self.mode,
            "confidence": self.confidence,
            "sources": json.loads(self.sources_json) if self.sources_json else [],
            "follow_ups": json.loads(self.follow_ups_json) if self.follow_ups_json else [],
            "projects": json.loads(self.projects_json) if self.projects_json else [],
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class IndexedDocument(Base):
    __tablename__ = "indexed_documents"

    doc_id = Column(String(160), primary_key=True)
    file_path = Column(String(500), nullable=False)
    file_hash = Column(String(64), nullable=False)
    embedding_backend = Column(String(64), nullable=False)
    title = Column(String(240), nullable=False)
    category = Column(String(64), nullable=False, default="general")
    project = Column(String(160), nullable=True)
    source = Column(String(240), nullable=False, default="local")
    chunk_count = Column(Integer, nullable=False, default=0)
    updated_at = Column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False)

    chunks = relationship(
        "VectorChunk",
        back_populates="document",
        cascade="all, delete-orphan",
    )


class VectorChunk(Base):
    __tablename__ = "vector_chunks"

    chunk_id = Column(String(200), primary_key=True)
    doc_id = Column(String(160), ForeignKey("indexed_documents.doc_id", ondelete="CASCADE"), nullable=False, index=True)
    chunk_index = Column(Integer, nullable=False, default=0)
    content = Column(Text, nullable=False)
    metadata_json = Column(Text, nullable=False)
    embedding_b64 = Column(Text, nullable=False)
    embedding_dim = Column(Integer, nullable=False, default=0)
    embedding_backend = Column(String(64), nullable=False)

    document = relationship("IndexedDocument", back_populates="chunks")


_engine = None
_SessionLocal = None


def init_engine(database_url: Optional[str] = None):
    global _engine, _SessionLocal
    url = database_url or get_settings().database_url
    if url.startswith("sqlite:///"):
        STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        connect_args = {"check_same_thread": False}
    else:
        connect_args = {}

    _engine = create_engine(url, connect_args=connect_args, future=True)

    if url.startswith("sqlite:///"):
        @event.listens_for(_engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()

    _SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False, expire_on_commit=False)
    Base.metadata.create_all(bind=_engine)
    return _engine


def get_session():
    global _SessionLocal
    if _SessionLocal is None:
        init_engine()
    return _SessionLocal()


def get_db():
    db = get_session()
    try:
        yield db
    finally:
        db.close()


def ensure_conversation(db, conversation_id: str, mode: str = "general", title_hint: Optional[str] = None) -> Conversation:
    conv = db.get(Conversation, conversation_id)
    if conv is None:
        title = (title_hint or "New conversation").strip()[:72]
        conv = Conversation(id=conversation_id, mode=mode, title=title or "New conversation")
        db.add(conv)
        db.commit()
    return conv


def get_conversation_messages(db, conversation_id: str, limit: int = 16) -> List[Dict[str, Any]]:
    rows = (
        db.query(Message)
        .filter(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.desc(), Message.id.desc())
        .limit(limit)
        .all()
    )
    rows.reverse()
    return [r.to_dict() for r in rows]
