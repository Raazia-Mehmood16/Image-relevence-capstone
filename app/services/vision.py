from datetime import datetime

from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.config import settings
from app.models import Image, ProcessingStatus, CostLogEntry
from app.schemas import ImageTags
from app.providers.base import VisionProvider


def classify_and_validate(provider: VisionProvider, image: Image, db: Session) -> bool:
    """Runs one image through the vision provider, validates the response against
    ImageTags, and persists the result. Returns True on success (schema-valid,
    whether or not confidence was high), False on failure (caller retries).

    Requirement: 'Never trust invalid model output' -- an exception here means the
    raw response was structurally wrong, and the image is left pending for retry,
    never written with guessed/partial data.
    """
    try:
        raw, cost = provider.classify(image.path)
    except Exception as e:
        db.add(CostLogEntry(
            call_type="vision", provider=provider.name, target_type="image",
            target_id=image.id, cost_usd=0.0, success=False,
        ))
        image.last_error = f"provider call failed: {e}"
        db.commit()
        return False

    db.add(CostLogEntry(
        call_type="vision", provider=provider.name, target_type="image",
        target_id=image.id, cost_usd=cost, success=True,
    ))

    try:
        tags = ImageTags.model_validate(raw)
    except ValidationError as e:
        image.last_error = f"schema validation failed: {e}"
        db.commit()
        return False  # invalid shape -- never trusted, never written

    image.subject = tags.subject
    image.category = tags.category
    image.attributes = tags.attributes
    image.caption = tags.caption
    image.confidence = tags.confidence
    image.last_error = None
    image.processed_at = datetime.utcnow()

    if tags.confidence < settings.LOW_CONFIDENCE_THRESHOLD:
        image.status = ProcessingStatus.flagged  # flagged for human review, not silently accepted
    else:
        image.status = ProcessingStatus.done

    db.commit()
    return True
