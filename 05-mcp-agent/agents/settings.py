"""Runtime settings (environment variables, all optional)."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model: str = os.getenv("LLM_MODEL", "qwen2.5-coder:7b")
    llm_timeout_s: float = float(os.getenv("LLM_TIMEOUT_S", "120"))
    news_limit: int = int(os.getenv("NEWS_LIMIT", "5"))


SETTINGS = Settings()
