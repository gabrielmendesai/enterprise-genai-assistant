from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from src.config.settings import Settings, load_settings


SUPPORTED_PROVIDERS = {"gemini"}


def validate_provider(settings: Settings) -> None:
    if settings.ai_provider not in SUPPORTED_PROVIDERS:
        raise ValueError(f"Unsupported AI_PROVIDER: {settings.ai_provider}")


def require_gemini_api_key(settings: Settings) -> str:
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY was not found. Add it to a .env file before calling Gemini.")

    return settings.gemini_api_key


def get_embedding_model(settings: Settings | None = None) -> Embeddings:
    settings = settings or load_settings()
    validate_provider(settings)

    if settings.ai_provider == "gemini":
        api_key = require_gemini_api_key(settings)
        return GoogleGenerativeAIEmbeddings(
            model=settings.gemini_embedding_model,
            google_api_key=api_key,
        )

    raise ValueError(f"Unsupported AI_PROVIDER: {settings.ai_provider}")


def get_chat_model(settings: Settings | None = None) -> BaseChatModel:
    settings = settings or load_settings()
    validate_provider(settings)

    if settings.ai_provider == "gemini":
        api_key = require_gemini_api_key(settings)
        return ChatGoogleGenerativeAI(
            model=settings.gemini_chat_model,
            google_api_key=api_key,
            temperature=0,
        )

    raise ValueError(f"Unsupported AI_PROVIDER: {settings.ai_provider}")
