"""Minimal LLM and embedding protocols plus Gemini SDK adapters."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class LLMClient(Protocol):
    """Minimal text-generation protocol for offline testing and provider swaps."""

    def generate(self, prompt: str) -> str:
        ...


@runtime_checkable
class EmbeddingClient(Protocol):
    """Minimal text-embedding protocol."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


class GeminiClient:
    """Thin wrapper around the official `google-genai` SDK for text generation."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is required for live Gemini calls. "
                "Set it in your environment or .env file."
            )
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "GeminiClient requires `google-genai`. Install it with `pip install google-genai`."
            ) from exc
        self._client = genai.Client(api_key=api_key)
        self.model = model

    def generate(self, prompt: str) -> str:
        response = self._client.models.generate_content(
            model=self.model,
            contents=prompt,
        )
        return (response.text or "").strip()


class GeminiEmbeddingClient:
    """Thin wrapper around `google-genai` embeddings."""

    def __init__(self, api_key: str, model: str = "text-embedding-004") -> None:
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is required for live Gemini embeddings. "
                "Set it in your environment or .env file."
            )
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "GeminiEmbeddingClient requires `google-genai`. "
                "Install it with `pip install google-genai`."
            ) from exc
        self._client = genai.Client(api_key=api_key)
        self.model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self._client.models.embed_content(
            model=self.model,
            contents=texts,
        )
        return [list(item.values) for item in response.embeddings]
