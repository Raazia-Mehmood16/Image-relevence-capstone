from typing import List, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


class ImageTags(BaseModel):
    """The contract every vision-model response must satisfy before we trust it.

    Any response that fails to parse into this shape (missing field, wrong type,
    confidence out of range, empty subject, etc.) is treated as INVALID and is
    retried or flagged -- never silently accepted. See app/services/vision.py.
    """
    subject: str = Field(..., min_length=1, max_length=120)
    category: str = Field(..., min_length=1, max_length=80)
    attributes: List[str] = Field(default_factory=list)
    caption: str = Field(..., min_length=1, max_length=500)
    confidence: float = Field(..., ge=0.0, le=1.0)

    @field_validator("subject", "category", "caption")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be blank")
        return v.strip()

    @field_validator("attributes")
    @classmethod
    def clean_attrs(cls, v: List[str]) -> List[str]:
        return [a.strip() for a in v if a and a.strip()]


class SuggestionOut(BaseModel):
    suggestion_id: Optional[int] = None
    image_id: int
    filename: str
    subject: str
    category: str
    caption: str
    confidence: float
    similarity: float
    rank: int
    guard_approved: bool
    guard_reason: str
    review_status: str

    model_config = ConfigDict(from_attributes=True)


class PostImagesResponse(BaseModel):
    post_id: int
    post_title: str
    has_confident_match: bool
    top_suggestion: Optional[SuggestionOut] = None
    candidates: List[SuggestionOut]


class ReviewAction(BaseModel):
    note: Optional[str] = None
