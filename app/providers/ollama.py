"""
Fully-local real path: a running Ollama daemon with a vision model (e.g. llava,
moondream) and an embedding model (e.g. all-minilm). No API key, works offline,
$0 forever. Set VISION_PROVIDER=ollama / EMBEDDING_PROVIDER=ollama and make sure
`ollama serve` is running with the models pulled (`ollama pull llava`).
"""
import base64
import json
from typing import List, Tuple

import requests

from app.config import settings
from app.providers.base import VisionProvider, EmbeddingProvider
from app.providers.gemini import TAG_SCHEMA_PROMPT  # same contract, reused verbatim


class OllamaVisionProvider(VisionProvider):
    name = "ollama"

    def classify(self, image_path: str) -> Tuple[dict, float]:
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode("utf-8")

        resp = requests.post(
            f"{settings.OLLAMA_HOST}/api/generate",
            json={
                "model": settings.OLLAMA_VISION_MODEL,
                "prompt": TAG_SCHEMA_PROMPT,
                "images": [img_b64],
                "format": "json",
                "stream": False,
            },
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        raw = json.loads(data["response"])
        return raw, 0.0  # local model -- no per-call API cost, only your own compute


class OllamaEmbeddingProvider(EmbeddingProvider):
    name = "ollama"

    def embed(self, text: str) -> Tuple[List[float], float]:
        resp = requests.post(
            f"{settings.OLLAMA_HOST}/api/embeddings",
            json={"model": settings.OLLAMA_EMBEDDING_MODEL, "prompt": text},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["embedding"], 0.0
