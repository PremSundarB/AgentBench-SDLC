from __future__ import annotations

import base64
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.agents.ollama_client import ChatClient, OllamaClient


@dataclass(slots=True)
class VisionDiagnosis:
    bug_diagnosis: str
    likely_failing_component: str
    suggested_fix: str
    model: str
    latency_ms: float
    mocked: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class VisionDebugAgent:
    def __init__(
        self,
        model: str | None = None,
        client: ChatClient | None = None,
        *,
        allow_mock: bool = True,
    ) -> None:
        self.model = model or os.getenv("OLLAMA_VISION_MODEL", "llama3.2-vision:11b")
        self._client = client
        self.allow_mock = allow_mock

    def diagnose(
        self, screenshot: str | Path | bytes, error_log: str, code_snippet: str
    ) -> VisionDiagnosis:
        started = time.perf_counter()
        try:
            client = self._client or OllamaClient()
            response = client.chat(
                model=self.model,
                messages=[{
                    "role": "user",
                    "content": (
                        "Analyze the screenshot, error log, and code. Return JSON keys "
                        "bug_diagnosis, likely_failing_component, suggested_fix.\n\n"
                        f"Error log:\n{error_log}\n\nCode:\n{code_snippet}"
                    ),
                    "images": [_image_base64(screenshot)],
                }],
                format="json",
            )
            content = response.get("message", {}).get("content", "{}")
            payload = json.loads(content) if isinstance(content, str) else content
            return VisionDiagnosis(
                bug_diagnosis=str(payload.get("bug_diagnosis", "Unknown visual defect")),
                likely_failing_component=str(payload.get("likely_failing_component", "unknown")),
                suggested_fix=str(payload.get("suggested_fix", "Inspect the logged failure.")),
                model=self.model,
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        except Exception:
            if not self.allow_mock:
                raise
            return VisionDiagnosis(
                bug_diagnosis=f"Vision model unavailable; log-only analysis: {error_log[:240]}",
                likely_failing_component="unknown",
                suggested_fix=(
                    "Install/pull the configured Ollama vision model, then rerun diagnosis."
                ),
                model="mock",
                latency_ms=(time.perf_counter() - started) * 1000,
                mocked=True,
            )


def _image_base64(image: str | Path | bytes) -> str:
    data = image if isinstance(image, bytes) else Path(image).read_bytes()
    return base64.b64encode(data).decode("ascii")
