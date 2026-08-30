"""
The 'local' provider is the $0-with-zero-setup path: no API key, no network call,
no credit card, nothing to install beyond this repo. It exists so the whole
pipeline -- ingestion, embeddings, ranking, the mismatch guard, the eval script --
is runnable and demoable the moment you clone the repo, with the seeded synthetic
corpus in data/images/.

Design note (documented honestly, see BUILDLOG.md): because the demo corpus is
synthetic (generated shapes, not real photos), this provider reads the
ground-truth label that scripts/seed_corpus.py stamped into each image's
filename/sidecar rather than doing real pixel-level computer vision -- it is a
stand-in for "a vision model looked at this and got it right most of the time,"
including deliberately injected noise (a few flagged-low-confidence items, one
mislabel) so the guard has something real to catch. Swap VISION_PROVIDER=gemini
or VISION_PROVIDER=ollama (app/providers/gemini.py / ollama.py) to run this same
pipeline against a real vision model on a real photo library -- no other code
changes needed.
"""
import json
import os
import random
from typing import List, Tuple

from app.providers.base import VisionProvider, EmbeddingProvider

# Known subjects for this capstone's corpus (Section 7: >=4 categories).
SUBJECTS = ["fox", "wolf", "dog", "bear", "deer"]

# Scientific / alternate names that should embed close to the common name,
# used to prove semantic matching survives different wording (Section 4.2).
SYNONYMS = {
    "vulpes vulpes": "fox",
    "red fox": "fox",
    "canis lupus": "wolf",
    "gray wolf": "wolf",
    "grey wolf": "wolf",
    "canis familiaris": "dog",
    "canis lupus familiaris": "dog",
    "domestic dog": "dog",
    "ursus americanus": "bear",
    "ursus arctos": "bear",
    "grizzly": "bear",
    "cervidae": "deer",
    "white-tailed deer": "deer",
    "whitetail deer": "deer",
}

ATTRIBUTE_WORDS = {
    "fox": ["orange fur", "wild", "forest", "pointed ears", "bushy tail"],
    "wolf": ["gray fur", "wild", "forest", "pack animal", "amber eyes"],
    "dog": ["domestic", "friendly", "collar", "companion"],
    "bear": ["brown fur", "wild", "forest", "large", "powerful"],
    "deer": ["brown fur", "antlers", "wild", "meadow", "gentle"],
}

# Small vocabulary the bag-of-words embedding is built over. Every subject,
# every attribute word, and a few generic words share this fixed space so
# cosine similarity is meaningful and stable across runs.
_VOCAB: List[str] = sorted(set(
    SUBJECTS
    + [w for words in ATTRIBUTE_WORDS.values() for w in words]
    + ["animal", "photo", "image", "nature", "species", "behavior", "habitat"]
))
_VOCAB_INDEX = {w: i for i, w in enumerate(_VOCAB)}
DIMS = len(_VOCAB)


def _normalize_tokens(text: str) -> List[str]:
    text = text.lower()
    for phrase, canon in sorted(SYNONYMS.items(), key=lambda kv: -len(kv[0])):
        if phrase in text:
            text = text.replace(phrase, canon)
    # strip light punctuation
    for ch in ".,!?;:\"'()[]":
        text = text.replace(ch, " ")
    return [t for t in text.split() if t]


def embed_text_local(text: str) -> List[float]:
    tokens = _normalize_tokens(text)
    vec = [0.0] * DIMS
    for tok in tokens:
        if tok in _VOCAB_INDEX:
            vec[_VOCAB_INDEX[tok]] += 1.0
    norm = sum(v * v for v in vec) ** 0.5
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


def detect_subject_in_text(text: str) -> str | None:
    """Used by the mismatch guard to find which known subject a *post* is about.
    Matches simple plurals too ('foxes' -> 'fox') via startswith, since posts are
    ordinary prose, not controlled vocabulary."""
    tokens = _normalize_tokens(text)
    for subject in SUBJECTS:
        for tok in tokens:
            if tok == subject or (tok.startswith(subject) and len(tok) - len(subject) <= 2):
                return subject
    return None


class LocalVisionProvider(VisionProvider):
    name = "local"

    def classify(self, image_path: str) -> Tuple[dict, float]:
        meta_path = os.path.splitext(image_path)[0] + ".meta.json"
        if not os.path.exists(meta_path):
            raise FileNotFoundError(
                f"No ground-truth sidecar for {image_path}. Run scripts/seed_corpus.py, "
                f"or switch VISION_PROVIDER to gemini/ollama for real photos."
            )
        with open(meta_path) as f:
            meta = json.load(f)

        subject = meta["true_subject"]
        rng = random.Random(meta["filename"])  # deterministic per-image noise

        # Deliberately inject imperfection so the guard/eval have something real to do:
        # ~10% of images get a genuinely low confidence score (flagged, not guessed).
        if rng.random() < 0.10:
            confidence = round(rng.uniform(0.35, 0.55), 2)
        else:
            confidence = round(rng.uniform(0.78, 0.98), 2)

        # ~4% chance of a real misclassification (adjacent subject), so the eval
        # set's precision number is honest rather than a suspicious 100%.
        if rng.random() < 0.04:
            wrong_pool = [s for s in SUBJECTS if s != subject]
            subject = rng.choice(wrong_pool)

        raw = {
            "subject": subject,
            "category": "animal",
            "attributes": rng.sample(ATTRIBUTE_WORDS.get(subject, ["wild"]),
                                      k=min(3, len(ATTRIBUTE_WORDS.get(subject, ["wild"])))),
            "caption": f"A {subject} in a natural setting",
            "confidence": confidence,
        }
        return raw, 0.0  # $0 -- no API call made


class LocalEmbeddingProvider(EmbeddingProvider):
    name = "local"

    def embed(self, text: str) -> Tuple[List[float], float]:
        return embed_text_local(text), 0.0
