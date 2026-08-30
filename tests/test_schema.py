import pytest
from pydantic import ValidationError

from app.schemas import ImageTags


def test_valid_tags_parse():
    tags = ImageTags.model_validate({
        "subject": "red fox", "category": "animal",
        "attributes": ["orange fur", "wild"],
        "caption": "A red fox standing in a forest", "confidence": 0.94,
    })
    assert tags.subject == "red fox"
    assert tags.confidence == 0.94


def test_confidence_out_of_range_rejected():
    with pytest.raises(ValidationError):
        ImageTags.model_validate({
            "subject": "red fox", "category": "animal", "attributes": [],
            "caption": "A fox.", "confidence": 1.4,
        })


def test_missing_field_rejected():
    with pytest.raises(ValidationError):
        ImageTags.model_validate({
            "subject": "red fox", "category": "animal", "attributes": [],
            "confidence": 0.9,  # caption missing
        })


def test_blank_subject_rejected():
    with pytest.raises(ValidationError):
        ImageTags.model_validate({
            "subject": "   ", "category": "animal", "attributes": [],
            "caption": "A fox.", "confidence": 0.9,
        })


def test_wrong_type_rejected():
    with pytest.raises(ValidationError):
        ImageTags.model_validate({
            "subject": "red fox", "category": "animal",
            "attributes": "orange fur",  # should be a list, not a string
            "caption": "A fox.", "confidence": 0.9,
        })
