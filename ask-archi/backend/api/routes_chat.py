import json
import uuid
from typing import Dict, List

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from backend.ai.guardrails import (
    build_context_block,
    detect_prompt_injection,
    injection_refusal_response,
    missing_api_key_response,
    sanitize_user_text,
    scrub_secrets,
)
from backend.ai.llm_provider import (
    LLMError,
    LLMNotConfiguredError,
    LLMTimeoutError,
    get_llm_provider,
)
from backend.ai.prompts import build_system_prompt, default_follow_ups, extract_follow_ups
from backend.api.rate_limit import limiter
from backend.api.schemas import ChatRequest, ConversationResetRequest
from backend.api.services import AppServices
from backend.config.settings import get_settings
from backend.knowledge.db import (
    Conversation,
    Message,
    ensure_conversation,
    get_conversation_messages,
    get_session,
)

router = APIRouter(tags=["chat"])


def _sse_event(event_name: str, data: Dict) -> str:
    return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _build_llm_messages(
    history: List[Dict[str, str]],
    context_block: str,
    user_query: str,
    max_history: int,
) -> List[Dict[str, str]]:
    msgs: List[Dict[str, str]] = []
    for item in history[-max_history:]:
        role = item.get("role")
        content = (item.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            msgs.append({"role": role, "content": content[:3000]})
    msgs.append(
        {
            "role": "user",
            "content": (
                f"{context_block}\n\n"
                "<user_query>\n"
                f"{user_query}\n"
                "</user_query>\n"
                "Answer the user query strictly using <trusted_knowledge> and follow your mode rules."
            ),
        }
    )
    return msgs


def _save_message(
    conversation_id: str,
    role: str,
    content: str,
    mode: str,
    confidence: str | None = None,
    sources: list | None = None,
    follow_ups: list | None = None,
    projects: list | None = None,
) -> None:
    db = get_session()
    try:
        conv = db.get(Conversation, conversation_id)
        if conv is not None:
            conv.mode = mode
        msg = Message(
            conversation_id=conversation_id,
            role=role,
            content=content,
            mode=mode,
            confidence=confidence,
            sources_json=json.dumps(sources or [], ensure_ascii=False),
            follow_ups_json=json.dumps(follow_ups or [], ensure_ascii=False),
            projects_json=json.dumps(projects or [], ensure_ascii=False),
        )
        db.add(msg)
        db.commit()
    finally:
        db.close()


def _retrieval_query_with_followup(user_query: str, history: List[Dict[str, str]]) -> str:
    """Enrich short follow-up questions with the previous user message for stronger RAG recall."""
    words = user_query.split()
    followup_markers = {"it", "that", "this", "they", "them", "its", "their", "more", "details", "stack", "tech", "why", "how"}
    if len(words) <= 7 or any(w.lower().strip("?.!,") in followup_markers for w in words[:4]):
        prev_users = [m["content"] for m in history if m.get("role") == "user"]
        if prev_users:
            return f"{prev_users[-1]} {user_query}"
    return user_query


@router.get("/api/conversations")
def list_conversations():
    db = get_session()
    try:
        rows = db.query(Conversation).order_by(Conversation.updated_at.desc()).limit(40).all()
        return {
            "conversations": [
                {
                    "id": c.id,
                    "title": c.title,
                    "mode": c.mode,
                    "created_at": c.created_at.isoformat() if c.created_at else None,
                    "updated_at": c.updated_at.isoformat() if c.updated_at else None,
                }
                for c in rows
            ]
        }
    finally:
        db.close()


@router.get("/api/conversations/{conversation_id}")
def get_conversation(conversation_id: str):
    db = get_session()
    try:
        conv = db.get(Conversation, conversation_id)
        if conv is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return {
            "id": conv.id,
            "title": conv.title,
            "mode": conv.mode,
            "messages": [m.to_dict() for m in conv.messages],
        }
    finally:
        db.close()


@router.post("/api/conversations/reset")
def reset_conversations(payload: ConversationResetRequest):
    db = get_session()
    try:
        if payload.delete_all:
            count = db.query(Conversation).count()
            db.query(Message).delete()
            db.query(Conversation).delete()
            db.commit()
            return {"status": "reset", "deleted_conversations": count}

        if not payload.conversation_id:
            return {"status": "ok", "deleted_conversations": 0}

        conv = db.get(Conversation, payload.conversation_id)
        if conv is not None:
            db.delete(conv)
            db.commit()
            return {"status": "reset", "conversation_id": payload.conversation_id, "deleted_conversations": 1}
        return {"status": "ok", "conversation_id": payload.conversation_id, "deleted_conversations": 0}
    finally:
        db.close()


@router.post("/api/chat")
@limiter.limit(lambda: get_settings().rate_limit_chat)
async def chat(payload: ChatRequest, request: Request):
    services: AppServices = request.app.state.services
    s = services.settings

    user_query = sanitize_user_text(payload.message, max_chars=s.max_message_chars)
    if not user_query:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    conversation_id = (payload.conversation_id or uuid.uuid4().hex[:16]).strip()
    db = get_session()
    try:
        ensure_conversation(db, conversation_id, mode=payload.mode, title_hint=user_query[:60])
        stored_history = get_conversation_messages(db, conversation_id, limit=s.max_history_messages)
    finally:
        db.close()

    # Combine stored DB history or client-passed history if session is brand new
    history: List[Dict[str, str]]
    if stored_history:
        history = [{"role": m["role"], "content": m["content"]} for m in stored_history]
    elif payload.history:
        history = [{"role": h.role, "content": sanitize_user_text(h.content, 3000)} for h in payload.history]
    else:
        history = []

    _save_message(conversation_id, "user", user_query, mode=payload.mode)

    # Guardrail: prompt injection check
    is_injection, _matched = detect_prompt_injection(user_query)
    if is_injection:
        refusal = injection_refusal_response()
        follow_ups = default_follow_ups(payload.mode)
        _save_message(conversation_id, "assistant", refusal, mode=payload.mode, confidence="high", sources=[], follow_ups=follow_ups, projects=[])
        if not payload.stream:
            return {
                "conversation_id": conversation_id,
                "mode": payload.mode,
                "answer": refusal,
                "confidence": "high",
                "sources": [],
                "projects": [],
                "follow_ups": follow_ups,
                "llm_configured": s.active_llm_key_configured(),
                "guardrail_triggered": True,
            }

        async def _refusal_stream():
            yield _sse_event(
                "meta",
                {
                    "conversation_id": conversation_id,
                    "mode": payload.mode,
                    "confidence": "high",
                    "sources": [],
                    "projects": [],
                    "llm_configured": s.active_llm_key_configured(),
                    "provider": s.llm_provider,
                    "model": s.active_llm_model(),
                },
            )
            yield _sse_event("token", {"text": refusal})
            yield _sse_event(
                "done",
                {
                    "conversation_id": conversation_id,
                    "answer": refusal,
                    "confidence": "high",
                    "sources": [],
                    "projects": [],
                    "follow_ups": follow_ups,
                    "guardrail_triggered": True,
                },
            )

        return StreamingResponse(_refusal_stream(), media_type="text/event-stream")

    # RAG retrieval
    rag_query = _retrieval_query_with_followup(user_query, history)
    results, confidence = services.retriever.retrieve(rag_query)
    sources = [r.to_source_dict() for r in results]
    projects = services.retriever.match_projects(rag_query, results, limit=3)

    context_block = build_context_block(results)
    system_prompt = build_system_prompt(payload.mode, confidence)
    llm_messages = _build_llm_messages(history, context_block, user_query, s.max_history_messages)

    provider = get_llm_provider(s)
    llm_configured = s.active_llm_key_configured()

    # Honest fallback when LLM API key is missing
    if not llm_configured:
        answer = missing_api_key_response(provider.name, provider.model, results, confidence)
        follow_ups = default_follow_ups(payload.mode)
        _save_message(
            conversation_id,
            "assistant",
            answer,
            mode=payload.mode,
            confidence=confidence,
            sources=sources,
            follow_ups=follow_ups,
            projects=projects,
        )
        if not payload.stream:
            return {
                "conversation_id": conversation_id,
                "mode": payload.mode,
                "answer": answer,
                "confidence": confidence,
                "sources": sources,
                "projects": projects,
                "follow_ups": follow_ups,
                "llm_configured": False,
                "warning": f"{provider.name} API key is not configured; returned verified RAG excerpts.",
            }

        async def _missing_key_stream():
            yield _sse_event(
                "meta",
                {
                    "conversation_id": conversation_id,
                    "mode": payload.mode,
                    "confidence": confidence,
                    "sources": sources,
                    "projects": projects,
                    "llm_configured": False,
                    "provider": provider.name,
                    "model": provider.model,
                },
            )
            yield _sse_event("token", {"text": answer})
            yield _sse_event(
                "done",
                {
                    "conversation_id": conversation_id,
                    "answer": answer,
                    "confidence": confidence,
                    "sources": sources,
                    "projects": projects,
                    "follow_ups": follow_ups,
                    "warning": f"{provider.name} API key is not configured; returned verified RAG excerpts.",
                },
            )

        return StreamingResponse(_missing_key_stream(), media_type="text/event-stream")

    # Non-streaming live LLM response
    if not payload.stream:
        try:
            raw_answer = await provider.generate(system_prompt, llm_messages)
        except LLMTimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc
        except (LLMNotConfiguredError, LLMError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        clean_answer, follow_ups = extract_follow_ups(scrub_secrets(raw_answer))
        if not follow_ups:
            follow_ups = default_follow_ups(payload.mode)

        _save_message(
            conversation_id,
            "assistant",
            clean_answer,
            mode=payload.mode,
            confidence=confidence,
            sources=sources,
            follow_ups=follow_ups,
            projects=projects,
        )
        return {
            "conversation_id": conversation_id,
            "mode": payload.mode,
            "answer": clean_answer,
            "confidence": confidence,
            "sources": sources,
            "projects": projects,
            "follow_ups": follow_ups,
            "llm_configured": True,
            "provider": provider.name,
            "model": provider.model,
        }

    # Streaming SSE live LLM response
    async def _stream_generator():
        yield _sse_event(
            "meta",
            {
                "conversation_id": conversation_id,
                "mode": payload.mode,
                "confidence": confidence,
                "sources": sources,
                "projects": projects,
                "llm_configured": True,
                "provider": provider.name,
                "model": provider.model,
            },
        )
        collected: List[str] = []
        hold_buffer = ""
        suppressing_followups = False
        try:
            async for chunk in provider.stream(system_prompt, llm_messages):
                safe_chunk = scrub_secrets(chunk)
                collected.append(safe_chunk)
                if suppressing_followups:
                    continue
                hold_buffer += safe_chunk
                marker_idx = hold_buffer.lower().find("<follow_ups>")
                if marker_idx != -1:
                    emit = hold_buffer[:marker_idx]
                    if emit:
                        yield _sse_event("token", {"text": emit})
                    suppressing_followups = True
                    hold_buffer = ""
                elif "<" in hold_buffer and len(hold_buffer) - hold_buffer.rfind("<") < 16:
                    # Hold tiny tail in case `<follow_ups>` spans chunk boundaries
                    safe_idx = hold_buffer.rfind("<")
                    emit = hold_buffer[:safe_idx]
                    if emit:
                        yield _sse_event("token", {"text": emit})
                    hold_buffer = hold_buffer[safe_idx:]
                else:
                    yield _sse_event("token", {"text": hold_buffer})
                    hold_buffer = ""

            if not suppressing_followups and hold_buffer:
                yield _sse_event("token", {"text": hold_buffer})

        except LLMTimeoutError as exc:
            yield _sse_event("error", {"code": "timeout", "message": str(exc)})
            return
        except (LLMNotConfiguredError, LLMError) as exc:
            yield _sse_event("error", {"code": "llm_error", "message": str(exc)})
            return
        except Exception:
            yield _sse_event("error", {"code": "internal", "message": "Unexpected error while streaming answer."})
            return

        full_raw = "".join(collected)
        clean_answer, follow_ups = extract_follow_ups(scrub_secrets(full_raw))
        if not follow_ups:
            follow_ups = default_follow_ups(payload.mode)

        _save_message(
            conversation_id,
            "assistant",
            clean_answer,
            mode=payload.mode,
            confidence=confidence,
            sources=sources,
            follow_ups=follow_ups,
            projects=projects,
        )
        yield _sse_event(
            "done",
            {
                "conversation_id": conversation_id,
                "answer": clean_answer,
                "confidence": confidence,
                "sources": sources,
                "projects": projects,
                "follow_ups": follow_ups,
            },
        )

    return StreamingResponse(
        _stream_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
