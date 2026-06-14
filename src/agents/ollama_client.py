from __future__ import annotations

import os
from typing import Any, Protocol


class ChatClient(Protocol):
    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        format: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...


class OllamaClient:
    """Small adapter that keeps the Ollama SDK out of agent logic."""

    def __init__(self, host: str | None = None) -> None:
        try:
            from ollama import Client
        except ImportError as exc:
            raise RuntimeError("Install the 'ollama' package to use local models.") from exc
        self._client = Client(host=host or os.getenv("OLLAMA_HOST", "http://localhost:11434"))

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        format: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"model": model, "messages": messages}
        if format is not None:
            kwargs["format"] = format
        if options is not None:
            kwargs["options"] = options
        return self._client.chat(**kwargs)
