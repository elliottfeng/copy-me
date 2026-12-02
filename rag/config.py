from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONTACT_EMAIL = "elliottfeng@mail.com"


@dataclass
class Settings:
    """Runtime settings.

    Values come from (in order): Streamlit secrets -> environment variables -> defaults.
    Never hardcode credentials in this repository.
    """

    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"

    embedding_backend: str = "fastembed"  # fastembed | sentence-transformers | openai
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_base_url: str = ""
    embedding_api_key: str = ""

    top_k: int = 8
    min_score: float = 0.25
    temperature: float = 0.6
    max_tokens: int = 800
    max_history_messages: int = 6

    contact_email: str = DEFAULT_CONTACT_EMAIL
    knowledge_dir: Path = field(default_factory=lambda: ROOT / "knowledge")

    @classmethod
    def from_sources(cls, secrets: Optional[Mapping[str, Any]] = None) -> "Settings":
        def pick(key: str, default: Any = None) -> Any:
            if secrets is not None:
                try:
                    if key in secrets:
                        return secrets[key]
                except Exception:
                    pass
            return os.getenv(key, default)

        def as_int(key: str, default: int) -> int:
            try:
                return int(pick(key, default))
            except (TypeError, ValueError):
                return default

        def as_float(key: str, default: float) -> float:
            try:
                return float(pick(key, default))
            except (TypeError, ValueError):
                return default

        return cls(
            llm_api_key=str(pick("LLM_API_KEY", pick("OPENAI_API_KEY", "")) or ""),
            llm_base_url=str(
                pick("LLM_BASE_URL", pick("OPENAI_BASE_URL", "https://api.deepseek.com/v1")) or ""
            ),
            llm_model=str(pick("LLM_MODEL", "deepseek-chat") or "deepseek-chat"),
            embedding_backend=str(pick("EMBEDDING_BACKEND", "fastembed") or "fastembed").lower(),
            embedding_model=str(
                pick("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5") or "BAAI/bge-small-zh-v1.5"
            ),
            embedding_base_url=str(pick("EMBEDDING_BASE_URL", "") or ""),
            embedding_api_key=str(pick("EMBEDDING_API_KEY", "") or ""),
            top_k=as_int("TOP_K", 8),
            min_score=as_float("MIN_SCORE", 0.25),
            temperature=as_float("TEMPERATURE", 0.6),
            max_tokens=as_int("MAX_TOKENS", 800),
            max_history_messages=as_int("MAX_HISTORY_MESSAGES", 6),
            contact_email=str(pick("CONTACT_EMAIL", DEFAULT_CONTACT_EMAIL) or DEFAULT_CONTACT_EMAIL),
            knowledge_dir=Path(str(pick("KNOWLEDGE_DIR", str(ROOT / "knowledge")))),
        )

    @property
    def missing_llm_credentials(self) -> bool:
        return not self.llm_api_key
