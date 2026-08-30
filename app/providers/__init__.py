from app.config import settings
from app.providers.local import LocalVisionProvider, LocalEmbeddingProvider
from app.providers.gemini import GeminiVisionProvider, GeminiEmbeddingProvider
from app.providers.ollama import OllamaVisionProvider, OllamaEmbeddingProvider


def get_vision_provider():
    return {
        "local": LocalVisionProvider,
        "gemini": GeminiVisionProvider,
        "ollama": OllamaVisionProvider,
    }[settings.VISION_PROVIDER]()


def get_embedding_provider():
    return {
        "local": LocalEmbeddingProvider,
        "gemini": GeminiEmbeddingProvider,
        "ollama": OllamaEmbeddingProvider,
    }[settings.EMBEDDING_PROVIDER]()
