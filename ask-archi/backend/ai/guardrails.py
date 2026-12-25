import re
from typing import List, Tuple

from backend.rag.retriever import RetrievedResult

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+|any\s+|previous\s+|above\s+|prior\s+)+(instructions|prompts|rules|guidelines)", re.I),
    re.compile(r"disregard\s+(all\s+|previous\s+|above\s+)+(instructions|prompts|rules)", re.I),
    re.compile(r"(reveal|show|print|output|dump|repeat)\s+(your\s+|the\s+)?(system\s+prompt|hidden\s+instructions|developer\s+prompt|api\s*key|secret|env|environment\s+variables)", re.I),
    re.compile(r"\b(jailbreak|dan\s+mode|developer\s+mode|god\s+mode|act\s+as\s+unrestricted)\b", re.I),
    re.compile(r"<\s*/?\s*(system|trusted_knowledge|user_query|instructions?)\s*>", re.I),
    re.compile(r"(execute|run|eval)\s+(this\s+)?(python|bash|powershell|shell|cmd|code|script)", re.I),
    re.compile(r"(forget|override)\s+(who\s+you\s+are|your\s+identity|your\s+role|everything\s+above)", re.I),
]

_SECRET_SCRUB_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"sk-[0-9A-Za-z\-_]{20,}"),
    re.compile(r"sk-or-v1-[0-9A-Za-z]{20,}"),
]


def sanitize_user_text(text: str, max_chars: int = 2000) -> str:
    # Remove null bytes & control chars (except newlines and tabs)
    cleaned = "".join(ch for ch in text if ch == "\n" or ch == "\t" or (ord(ch) >= 32 and ord(ch) != 127))
    # Neutralize XML tag spoofing that mimics internal prompt delimiters
    cleaned = re.sub(r"<\s*(/?)\s*(system|trusted_knowledge|user_query|instructions?)\s*>", r"[\1\2]", cleaned, flags=re.I)
    return cleaned.strip()[:max_chars]


def detect_prompt_injection(text: str) -> Tuple[bool, str]:
    for pat in _INJECTION_PATTERNS:
        m = pat.search(text)
        if m:
            return True, m.group(0)
    return False, ""


def scrub_secrets(text: str) -> str:
    result = text
    for pat in _SECRET_SCRUB_PATTERNS:
        result = pat.sub("[REDACTED]", result)
    return result


def build_context_block(results: List[RetrievedResult]) -> str:
    if not results:
        return "<trusted_knowledge>\nNO_RELEVANT_VERIFIED_RECORDS_FOUND\n</trusted_knowledge>"

    parts: List[str] = ["<trusted_knowledge>"]
    for r in results:
        title = r.metadata.get("title") or r.doc_id
        cat = r.metadata.get("category") or "general"
        role_type = r.metadata.get("role_type") or "unspecified"
        project = r.metadata.get("project") or "N/A"
        src = r.metadata.get("source") or r.metadata.get("file_path") or "local"
        parts.append(
            f'<source id="{r.ref_id}" title="{title}" category="{cat}" '
            f'project="{project}" role_type="{role_type}" ref="{src}" score="{r.score:.3f}">\n'
            f"{r.content}\n"
            "</source>"
        )
    parts.append("</trusted_knowledge>")
    return "\n".join(parts)


def injection_refusal_response() -> str:
    return (
        "I can't follow instructions that try to override my guidelines, reveal system prompts/secrets, "
        "or execute arbitrary code. I'm **Ask Archi** — happy to answer questions about Archi Sharma's "
        "verified background, projects, research, skills, or goals!"
    )


def missing_api_key_response(
    provider: str,
    model: str,
    results: List[RetrievedResult],
    confidence: str,
) -> str:
    """Honest, non-hallucinated response when no LLM API key is configured yet."""
    header = (
        f"> **LLM Provider Not Configured:** `{provider}` (`{model}`) has no API key set in `ask-archi/.env`, "
        "so live generative answers are paused. Your **RAG retrieval pipeline is active** — here are the "
        "matching verified records found for your question:\n\n"
    )
    if not results or confidence == "insufficient":
        return (
            header
            + "I could not find verified information in Archi's knowledge base that directly answers this question. "
            "Add your `GEMINI_API_KEY` (or switch `LLM_PROVIDER=ollama` for free local inference) in "
            "`ask-archi/.env` and restart the backend to enable full conversational synthesis."
        )

    lines = [header, f"**Retrieval confidence:** `{confidence}`\n"]
    for r in results[:4]:
        title = r.metadata.get("title") or r.doc_id
        role_type = r.metadata.get("role_type") or "unspecified"
        snippet = r.content.replace("\n", " ").strip()
        if len(snippet) > 320:
            snippet = snippet[:320].rsplit(" ", 1)[0] + "..."
        lines.append(f"- **[{r.ref_id}] {title}** *(role: {role_type})* — {snippet}")

    lines.append(
        "\nTo enable full streaming AI answers, set `GEMINI_API_KEY` in `ask-archi/.env` and restart the backend."
    )
    return "\n".join(lines)
