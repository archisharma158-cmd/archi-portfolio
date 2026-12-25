from pathlib import Path

import httpx
from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from backend.api.rate_limit import limiter
from backend.api.services import AppServices
from backend.config.settings import get_settings

router = APIRouter(tags=["voice"])

ALLOWED_AUDIO_EXTS = {".webm", ".wav", ".mp3", ".m4a", ".ogg"}
MAX_AUDIO_BYTES = 12 * 1024 * 1024


@router.post("/api/voice/transcribe")
@limiter.limit(lambda: get_settings().rate_limit_voice)
async def transcribe_audio(request: Request, file: UploadFile = File(...)):
    """Optional server-side speech-to-text endpoint (OpenAI Whisper or Gemini audio).

    The frontend uses the free browser Web Speech API directly when supported; this endpoint
    serves as a server-side fallback when a transcription API key is configured.
    """
    services: AppServices = request.app.state.services
    s = services.settings

    ext = Path(file.filename or "audio.webm").suffix.lower() or ".webm"
    if ext not in ALLOWED_AUDIO_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported audio format '{ext}'.")

    audio_bytes = await file.read(MAX_AUDIO_BYTES + 1)
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio file exceeds 12 MB limit.")
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Audio upload is empty.")

    pref = s.transcription_provider.lower().strip()
    if pref == "auto":
        if s.openai_api_key.strip():
            pref = "openai"
        elif s.gemini_api_key.strip():
            pref = "gemini"
        else:
            pref = "none"

    if pref == "none":
        raise HTTPException(
            status_code=503,
            detail=(
                "Server-side audio transcription is not configured (no OPENAI_API_KEY or GEMINI_API_KEY). "
                "Use the built-in browser Web Speech API microphone button (supported free in Chrome/Edge)."
            ),
        )

    mime_type = file.content_type or f"audio/{ext.lstrip('.')}"

    if pref == "openai":
        if not s.openai_api_key.strip():
            raise HTTPException(status_code=503, detail="OPENAI_API_KEY is required for OpenAI Whisper transcription.")
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    f"{s.openai_base_url.rstrip('/')}/audio/transcriptions",
                    headers={"Authorization": f"Bearer {s.openai_api_key.strip()}"},
                    data={"model": "whisper-1"},
                    files={"file": (file.filename or f"audio{ext}", audio_bytes, mime_type)},
                )
                resp.raise_for_status()
                text = (resp.json().get("text") or "").strip()
                return {"text": text, "provider": "openai:whisper-1"}
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Transcription failed: {type(exc).__name__}") from exc

    if pref == "gemini":
        if not s.gemini_api_key.strip():
            raise HTTPException(status_code=503, detail="GEMINI_API_KEY is required for Gemini audio transcription.")
        import base64

        model = s.gemini_model if s.gemini_model.startswith("models/") else f"models/{s.gemini_model}"
        url = f"https://generativelanguage.googleapis.com/v1beta/{model}:generateContent"
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": "Transcribe the spoken words accurately. Output only the plain transcript text."},
                        {
                            "inline_data": {
                                "mime_type": mime_type,
                                "data": base64.b64encode(audio_bytes).decode("ascii"),
                            }
                        },
                    ]
                }
            ]
        }
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    url,
                    headers={"x-goog-api-key": s.gemini_api_key.strip(), "Content-Type": "application/json"},
                    json=payload,
                )
                resp.raise_for_status()
                data = resp.json()
                parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts") or []
                text = "".join(p.get("text", "") for p in parts).strip()
                return {"text": text, "provider": f"gemini:{s.gemini_model}"}
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Gemini transcription failed: {type(exc).__name__}") from exc

    raise HTTPException(status_code=400, detail=f"Unsupported TRANSCRIPTION_PROVIDER: {pref}")
