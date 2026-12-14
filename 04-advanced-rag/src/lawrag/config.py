import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


def env(name: str, default: str) -> str:
    return os.getenv(name) or default


@dataclass(frozen=True)
class Settings:
    database_url: str = field(default_factory=lambda: env("DATABASE_URL", "postgresql://rag:rag@localhost:5436/rag_adv"))
    embed_model: str = field(default_factory=lambda: env("EMBED_MODEL", "BAAI/bge-m3"))
    embed_device: str = field(default_factory=lambda: env("EMBED_DEVICE", "cpu"))
    embed_dim: int = 1024
    chunk_size: int = 1200
    chunk_overlap: int = 200
    retriever: str = field(default_factory=lambda: env("RETRIEVER", "hybrid3_rerank"))
    top_k: int = field(default_factory=lambda: int(env("TOP_K", "5")))
    llm_provider: str = field(default_factory=lambda: env("LLM_PROVIDER", "openai"))
    llm_base_url: str = field(default_factory=lambda: env("LLM_BASE_URL", "http://localhost:8322/v1"))
    llm_api_key: str = field(default_factory=lambda: env("LLM_API_KEY", "local"))
    llm_model: str = field(default_factory=lambda: env("LLM_MODEL", "qwen3.8-27b"))
    llm_no_thinking: bool = field(default_factory=lambda: env("LLM_NO_THINKING", "0") == "1")
    llm_api_version: str = field(default_factory=lambda: env("LLM_API_VERSION", "2024-02-01"))
    data_dir: Path = ROOT / "data"


settings = Settings()
