from abc import ABC, abstractmethod
from typing import List, Tuple


class VisionProvider(ABC):
    """Anything that can look at an image path + return raw (unvalidated) tag data."""

    name: str = "base"

    @abstractmethod
    def classify(self, image_path: str) -> Tuple[dict, float]:
        """Returns (raw_json_dict, cost_usd). Raises on transport/API failure
        (caller is responsible for retries). Does NOT validate the schema --
        that happens one layer up in app/services/vision.py so every provider
        is held to the same contract."""
        raise NotImplementedError


class EmbeddingProvider(ABC):
    """Anything that can turn text into a fixed-size vector of floats."""

    name: str = "base"

    @abstractmethod
    def embed(self, text: str) -> Tuple[List[float], float]:
        """Returns (vector, cost_usd)."""
        raise NotImplementedError
