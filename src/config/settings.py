import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_AI_PROVIDER = "gemini"
DEFAULT_GEMINI_CHAT_MODEL = "gemini-2.5-flash"
DEFAULT_GEMINI_EMBEDDING_MODEL = "models/gemini-embedding-001"
DEFAULT_CHROMA_COLLECTION_NAME = "atlas_knowledge_base"


@dataclass(frozen=True)
class Settings:
    ai_provider: str
    gemini_api_key: str | None
    gemini_chat_model: str
    gemini_embedding_model: str
    chroma_collection_name: str


def load_settings() -> Settings:
    load_dotenv(ENV_PATH)

    return Settings(
        ai_provider=os.getenv("AI_PROVIDER", DEFAULT_AI_PROVIDER).lower(),
        gemini_api_key=os.getenv("GEMINI_API_KEY"),
        gemini_chat_model=os.getenv("GEMINI_CHAT_MODEL", DEFAULT_GEMINI_CHAT_MODEL),
        gemini_embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_GEMINI_EMBEDDING_MODEL),
        chroma_collection_name=os.getenv("CHROMA_COLLECTION_NAME", DEFAULT_CHROMA_COLLECTION_NAME),
    )
