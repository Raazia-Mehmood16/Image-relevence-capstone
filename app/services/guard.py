"""
The mismatch guard -- Section 4.3 of the brief. This is the decision core of the
whole capstone: given a post and a candidate image, decide whether recommending
that image is actually safe, and explain the verdict either way.

Three signals, checked in order (first failure wins):
  1. Subject/category conflict -- the post is clearly about one known subject
     (e.g. "fox") and the candidate is a *different* known subject (e.g. "wolf").
     This is the exact "wolf on a fox post" scenario from the brief.
  2. Similarity below threshold -- even with no explicit subject conflict, if the
     embeddings just aren't close enough, refuse rather than guess.
  3. Low vision confidence -- the image passed 1 and 2, but the original vision
     classification was itself flagged low-confidence; approve with a caution
     rather than presenting it as a clean match.

Thresholds are tuned against data/eval_set.json, not picked by feel -- see
scripts/eval.py and the precision number it prints, which is pasted in EVIDENCE.md
and README.md.
"""
from dataclasses import dataclass

from app.config import settings
from app.providers.local import detect_subject_in_text, SUBJECTS
from app.services.embeddings import cosine_similarity


@dataclass
class GuardVerdict:
    approved: bool
    reason: str
    similarity: float
    needs_review: bool = False


def evaluate_candidate(post_title: str, post_body: str, image_subject: str,
                        image_category: str, image_confidence: float,
                        post_vector, image_vector) -> GuardVerdict:
    similarity = cosine_similarity(post_vector, image_vector)

    expected_subject = detect_subject_in_text(f"{post_title} {post_body}")

    # 1. Subject-level conflict -- the headline scenario from the brief.
    if expected_subject and image_subject in SUBJECTS and image_subject != expected_subject:
        return GuardVerdict(
            approved=False,
            reason=f"Animal category mismatch: expected {expected_subject}, detected {image_subject}",
            similarity=similarity,
        )

    # 2. Not similar enough, even without a named conflict.
    if similarity < settings.SIMILARITY_THRESHOLD:
        return GuardVerdict(
            approved=False,
            reason=(
                f"No confident match: similarity {similarity:.2f} is below the "
                f"threshold {settings.SIMILARITY_THRESHOLD:.2f}"
                + (f"; post subject '{expected_subject}' not clearly depicted" if expected_subject else "")
            ),
            similarity=similarity,
        )

    # 3. Passed both hard checks, but the original tagging was itself uncertain.
    if image_confidence < settings.LOW_CONFIDENCE_THRESHOLD:
        return GuardVerdict(
            approved=True,
            reason=(
                f"Approved with caution: similarity {similarity:.2f} and subject match ok, "
                f"but original vision confidence was only {image_confidence:.2f}"
            ),
            similarity=similarity,
            needs_review=True,
        )

    return GuardVerdict(
        approved=True,
        reason=f"Approved: subject match ({image_subject}) and similarity {similarity:.2f} above threshold",
        similarity=similarity,
    )
