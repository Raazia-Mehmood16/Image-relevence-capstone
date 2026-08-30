"""
Real cloud path: Gemini Flash for vision, Gemini text-embedding-004 for embeddings.
Free tier, Google account only, no credit card (Section 10). Set VISION_PROVIDER=gemini
and/or EMBEDDING_PROVIDER=gemini and put GEMINI_API_KEY in .env to use this.

Not exercised in the seeded demo run (that uses the $0 'local' provider so the repo
works with zero setup) -- this is the wiring for pointing the same pipeline at a real
model and a real photo library.
"""
import base64
import json
from typing import List, Tuple

import requests

from app.config import settings
from app.providers.base import VisionProvider, EmbeddingProvider

TAG_SCHEMA_PROMPT = """You are an image tagging service. Look at this image and respond
with ONLY a JSON object (no markdown fences, no prose) matching exactly this shape:

{
  "subject": "<specific subject, e.g. 'red fox'>",
  "category": "<general category, e.g. 'animal'>",
  "attributes": ["<short attribute>", "..."],
  "caption": "<one sentence describing the image>",
  "confidence": <float 0.0-1.0, your own confidence in this classification>
}

Be specific about the subject (species-level for animals, not just 'animal').
If you are unsure, reflect that honestly in a lower confidence score rather than guessing.
"""


class GeminiVisionProvider(VisionProvider):
    name = "gemini"

    def classify(self, image_path: str) -> Tuple[dict, float]:
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode("utf-8")

        mime = "image/png" if image_path.lower().endswith("png") else "image/jpeg"
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{settings.GEMINI_VISION_MODEL}:generateContent?key={settings.GEMINI_API_KEY}"
        )
        payload = {
            "contents": [{
                "parts": [
                    {"text": TAG_SCHEMA_PROMPT},
                    {"inline_data": {"mime_type": mime, "data": img_b64}},
                ]
            }],
            "generationConfig": {"response_mime_type": "application/json"},
        }
        resp = requests.post(url, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        raw = json.loads(text)
        return raw, settings.GEMINI_VISION_COST_PER_CALL


class GeminiEmbeddingProvider(EmbeddingProvider):
    name = "gemini"

    def embed(self, text: str) -> Tuple[List[float], float]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{settings.GEMINI_EMBEDDING_MODEL}:embedContent?key={settings.GEMINI_API_KEY}"
        )
        payload = {
            "model": f"models/{settings.GEMINI_EMBEDDING_MODEL}",
            "content": {"parts": [{"text": text}]},
            "taskType": "SEMANTIC_SIMILARITY",
        }
        resp = requests.post(url, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        vector = data["embedding"]["values"]
        return vector, settings.GEMINI_EMBEDDING_COST_PER_CALL
