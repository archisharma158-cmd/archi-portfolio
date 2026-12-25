import json
from abc import ABC, abstractmethod
from typing import AsyncGenerator, Dict, List

import httpx

from backend.config.settings import Settings


class LLMError(Exception):
    """Base error raised by LLM providers without leaking secrets."""


class LLMNotConfiguredError(LLMError):
    """Raised when the active LLM provider lacks required credentials."""


class LLMTimeoutError(LLMError):
    """Raised when the upstream LLM request times out."""


class LLMProvider(ABC):
    name: str
    model: str

    @abstractmethod
    async def generate(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
    ) -> str:
        raise NotImplementedError

    @abstractmethod
    async def stream(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
    ) -> AsyncGenerator[str, None]:
        raise NotImplementedError


class GeminiProvider(LLMProvider):
    """Google Gemini REST API adapter (uses x-goog-api-key header, never query-string keys)."""

    def __init__(self, settings: Settings):
        self.name = "gemini"
        self.model = settings.gemini_model.strip()
        self.api_key = settings.gemini_api_key.strip()
        self.timeout = settings.llm_timeout_seconds
        self.temperature = settings.llm_temperature
        self.max_output_tokens = settings.llm_max_output_tokens

    def _model_path(self) -> str:
        return self.model if self.model.startswith("models/") else f"models/{self.model}"

    def _build_payload(self, system_prompt: str, messages: List[Dict[str, str]]) -> Dict:
        contents = []
        for msg in messages:
            role = "model" if msg["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": msg["content"]}]})
        return {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_output_tokens,
            },
        }

    def _headers(self) -> Dict[str, str]:
        if not self.api_key:
            raise LLMNotConfiguredError("GEMINI_API_KEY is not configured in backend environment variables.")
        return {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }

    async def generate(self, system_prompt: str, messages: List[Dict[str, str]]) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/{self._model_path()}:generateContent"
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(url, headers=self._headers(), json=self._build_payload(system_prompt, messages))
                if resp.status_code == 401 or resp.status_code == 403:
                    raise LLMError("Gemini API authentication failed. Please verify GEMINI_API_KEY.")
                if resp.status_code == 429:
                    raise LLMError("Gemini API rate limit reached. Please wait a moment and try again.")
                resp.raise_for_status()
                data = resp.json()
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError("Gemini API request timed out.") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Gemini API request failed: {type(exc).__name__}") from exc

        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMError("Gemini API returned no response candidates.")
        parts = candidates[0].get("content", {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts).strip()
        if not text:
            raise LLMError("Gemini API returned an empty response.")
        return text

    async def stream(self, system_prompt: str, messages: List[Dict[str, str]]) -> AsyncGenerator[str, None]:
        url = f"https://generativelanguage.googleapis.com/v1beta/{self._model_path()}:streamGenerateContent?alt=sse"
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                async with client.stream(
                    "POST",
                    url,
                    headers=self._headers(),
                    json=self._build_payload(system_prompt, messages),
                ) as resp:
                    if resp.status_code == 401 or resp.status_code == 403:
                        raise LLMError("Gemini API authentication failed. Please verify GEMINI_API_KEY.")
                    if resp.status_code == 429:
                        raise LLMError("Gemini API rate limit reached. Please wait a moment and try again.")
                    resp.raise_for_status()

                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if not raw or raw == "[DONE]":
                            continue
                        try:
                            chunk = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        candidates = chunk.get("candidates") or []
                        if not candidates:
                            continue
                        parts = candidates[0].get("content", {}).get("parts") or []
                        for part in parts:
                            token = part.get("text")
                            if token:
                                yield token
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError("Gemini API stream timed out.") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Gemini API stream failed: {type(exc).__name__}") from exc


class OpenAICompatibleProvider(LLMProvider):
    """Unified adapter for OpenAI, OpenRouter, and local Ollama (/v1/chat/completions)."""

    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float,
        temperature: float,
        max_output_tokens: int,
        require_key: bool = True,
        extra_headers: Dict[str, str] | None = None,
    ):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key.strip()
        self.model = model.strip()
        self.timeout = timeout
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.require_key = require_key
        self.extra_headers = extra_headers or {}

    def _headers(self) -> Dict[str, str]:
        if self.require_key and not self.api_key:
            raise LLMNotConfiguredError(f"{self.name.upper()} API key is not configured.")
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _messages(self, system_prompt: str, messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
        return [{"role": "system", "content": system_prompt}, *messages]

    async def generate(self, system_prompt: str, messages: List[Dict[str, str]]) -> str:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": self._messages(system_prompt, messages),
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
            "stream": False,
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(url, headers=self._headers(), json=payload)
                if resp.status_code == 401 or resp.status_code == 403:
                    raise LLMError(f"{self.name} authentication failed.")
                if resp.status_code == 429:
                    raise LLMError(f"{self.name} rate limit reached. Please try again shortly.")
                resp.raise_for_status()
                data = resp.json()
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"{self.name} request timed out.") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"{self.name} request failed: {type(exc).__name__}") from exc

        choices = data.get("choices") or []
        if not choices:
            raise LLMError(f"{self.name} returned no choices.")
        content = choices[0].get("message", {}).get("content", "")
        if not content:
            raise LLMError(f"{self.name} returned an empty response.")
        return content

    async def stream(self, system_prompt: str, messages: List[Dict[str, str]]) -> AsyncGenerator[str, None]:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": self._messages(system_prompt, messages),
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
            "stream": True,
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                async with client.stream("POST", url, headers=self._headers(), json=payload) as resp:
                    if resp.status_code == 401 or resp.status_code == 403:
                        raise LLMError(f"{self.name} authentication failed.")
                    if resp.status_code == 429:
                        raise LLMError(f"{self.name} rate limit reached. Please try again shortly.")
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if not raw or raw == "[DONE]":
                            continue
                        try:
                            chunk = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta", {}).get("content")
                        if delta:
                            yield delta
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"{self.name} stream timed out.") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"{self.name} stream failed: {type(exc).__name__}") from exc


def get_llm_provider(settings: Settings) -> LLMProvider:
    provider = settings.llm_provider.lower().strip()
    if provider == "gemini":
        return GeminiProvider(settings)
    if provider == "openai":
        return OpenAICompatibleProvider(
            name="openai",
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            timeout=settings.llm_timeout_seconds,
            temperature=settings.llm_temperature,
            max_output_tokens=settings.llm_max_output_tokens,
        )
    if provider == "openrouter":
        extra = {"X-Title": settings.openrouter_app_name}
        if settings.openrouter_site_url.strip():
            extra["HTTP-Referer"] = settings.openrouter_site_url.strip()
        return OpenAICompatibleProvider(
            name="openrouter",
            base_url=settings.openrouter_base_url,
            api_key=settings.openrouter_api_key,
            model=settings.openrouter_model,
            timeout=settings.llm_timeout_seconds,
            temperature=settings.llm_temperature,
            max_output_tokens=settings.llm_max_output_tokens,
            extra_headers=extra,
        )
    if provider == "ollama":
        return OpenAICompatibleProvider(
            name="ollama",
            base_url=settings.ollama_base_url,
            api_key="",
            model=settings.ollama_model,
            timeout=settings.llm_timeout_seconds,
            temperature=settings.llm_temperature,
            max_output_tokens=settings.llm_max_output_tokens,
            require_key=False,
        )
    raise LLMNotConfiguredError(f"Unsupported LLM_PROVIDER: {settings.llm_provider}")
