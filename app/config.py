import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    VISION_PROVIDER: str = os.getenv("VISION_PROVIDER", "local")
    EMBEDDING_PROVIDER: str = os.getenv("EMBEDDING_PROVIDER", "local")

    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GEMINI_VISION_MODEL: str = os.getenv("GEMINI_VISION_MODEL", "gemini-1.5-flash")
    GEMINI_EMBEDDING_MODEL: str = os.getenv("GEMINI_EMBEDDING_MODEL", "text-embedding-004")

    OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    OLLAMA_VISION_MODEL: str = os.getenv("OLLAMA_VISION_MODEL", "llava")
    OLLAMA_EMBEDDING_MODEL: str = os.getenv("OLLAMA_EMBEDDING_MODEL", "all-minilm")

    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./data/app.db")
    LOW_CONFIDENCE_THRESHOLD: float = float(os.getenv("LOW_CONFIDENCE_THRESHOLD", "0.6"))
    SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.35"))
    MAX_JOB_RETRIES: int = int(os.getenv("MAX_JOB_RETRIES", "3"))

    # Rough per-call cost estimates for tracking (USD). Free tiers are $0 but we still
    # track "what this would cost" so the habit and the ledger are real.
    GEMINI_VISION_COST_PER_CALL: float = 0.0007
    GEMINI_EMBEDDING_COST_PER_CALL: float = 0.0001


settings = Settings()
