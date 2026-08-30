import enum
from datetime import datetime

from sqlalchemy import (
    Column, Integer, String, Float, Text, DateTime, ForeignKey, Enum, Index, JSON, Boolean
)
from sqlalchemy.orm import relationship

from app.db import Base


class ProcessingStatus(str, enum.Enum):
    pending = "pending"
    processing = "processing"
    done = "done"
    failed = "failed"
    flagged = "flagged"  # schema-valid but low confidence


class SuggestionStatus(str, enum.Enum):
    pending = "pending"
    approved = "approved"
    rejected = "rejected"


class JobStatus(str, enum.Enum):
    queued = "queued"
    running = "running"
    completed = "completed"
    failed = "failed"


class Image(Base):
    __tablename__ = "images"

    id = Column(Integer, primary_key=True)
    filename = Column(String(255), nullable=False, unique=True)
    path = Column(String(512), nullable=False)

    # Vision output (schema-validated JSON, see app/schemas.py:ImageTags)
    subject = Column(String(120), index=True)
    category = Column(String(80), index=True)
    attributes = Column(JSON)
    caption = Column(Text)
    confidence = Column(Float)

    status = Column(Enum(ProcessingStatus), default=ProcessingStatus.pending, index=True)
    retry_count = Column(Integer, default=0)
    last_error = Column(Text, nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow)
    processed_at = Column(DateTime, nullable=True)

    embedding = relationship("ImageEmbedding", back_populates="image", uselist=False)

    __table_args__ = (
        Index("ix_images_status_category", "status", "category"),
    )


class ImageEmbedding(Base):
    __tablename__ = "image_embeddings"

    id = Column(Integer, primary_key=True)
    image_id = Column(Integer, ForeignKey("images.id"), nullable=False, unique=True, index=True)
    vector = Column(JSON, nullable=False)  # list[float] - fine at this corpus size (<=~500 imgs)
    dims = Column(Integer, nullable=False)
    model_name = Column(String(120))
    created_at = Column(DateTime, default=datetime.utcnow)

    image = relationship("Image", back_populates="embedding")


class Post(Base):
    __tablename__ = "posts"

    id = Column(Integer, primary_key=True)
    slug = Column(String(200), unique=True, index=True)
    title = Column(String(300), nullable=False)
    body = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    embedding = relationship("PostEmbedding", back_populates="post", uselist=False)


class PostEmbedding(Base):
    __tablename__ = "post_embeddings"

    id = Column(Integer, primary_key=True)
    post_id = Column(Integer, ForeignKey("posts.id"), nullable=False, unique=True, index=True)
    vector = Column(JSON, nullable=False)
    dims = Column(Integer, nullable=False)
    model_name = Column(String(120))
    created_at = Column(DateTime, default=datetime.utcnow)

    post = relationship("Post", back_populates="embedding")


class Suggestion(Base):
    """One ranked (post, image) pairing plus the mismatch guard's verdict on it."""
    __tablename__ = "suggestions"

    id = Column(Integer, primary_key=True)
    post_id = Column(Integer, ForeignKey("posts.id"), nullable=False, index=True)
    image_id = Column(Integer, ForeignKey("images.id"), nullable=False, index=True)

    similarity = Column(Float, nullable=False)
    rank = Column(Integer, nullable=False)  # 1 = top candidate for this post

    guard_approved = Column(Boolean, nullable=False)
    guard_reason = Column(Text, nullable=False)

    review_status = Column(Enum(SuggestionStatus), default=SuggestionStatus.pending, index=True)
    reviewed_at = Column(DateTime, nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow)

    post = relationship("Post")
    image = relationship("Image")

    __table_args__ = (
        Index("ix_suggestions_post_rank", "post_id", "rank"),
    )


class CostLogEntry(Base):
    """Per-call attribution for every vision/embedding call. Requirement: cost tracked, if AI is used."""
    __tablename__ = "cost_log"

    id = Column(Integer, primary_key=True)
    call_type = Column(String(40), nullable=False)  # "vision" | "embedding"
    provider = Column(String(40), nullable=False)
    target_type = Column(String(20), nullable=False)  # "image" | "post"
    target_id = Column(Integer, nullable=False)
    cost_usd = Column(Float, nullable=False, default=0.0)
    success = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)


class BatchJob(Base):
    """Tracks a background batch-classification run: progress, retries, failures."""
    __tablename__ = "batch_jobs"

    id = Column(Integer, primary_key=True)
    job_type = Column(String(40), nullable=False)  # "classify_images" | "embed_posts" | "embed_images"
    status = Column(Enum(JobStatus), default=JobStatus.queued, index=True)

    total_items = Column(Integer, default=0)
    processed_items = Column(Integer, default=0)
    failed_items = Column(Integer, default=0)

    started_at = Column(DateTime, nullable=True)
    finished_at = Column(DateTime, nullable=True)
    error_summary = Column(Text, nullable=True)
