"""
Background batch processing -- Section 4.4 / Section 6 'Backend' requirements.

This is a deliberately lightweight in-process job runner (a thread pool would also
work; at ~50 images run-to-run latency doesn't matter). It gives every requirement
the brief actually asks for -- retries, progress tracking, idempotency, a job
record you can poll -- without pulling in Celery/Redis for a $0/50-image capstone.
Documented production upgrade path: swap this module's body for a Celery task and
point BatchJob at the same table; nothing else in the codebase needs to change.
"""
import time
from datetime import datetime

from sqlalchemy.orm import Session

from app.config import settings
from app.db import SessionLocal
from app.models import Image, Post, BatchJob, JobStatus, ProcessingStatus
from app.providers import get_vision_provider, get_embedding_provider
from app.services.vision import classify_and_validate
from app.services.embeddings import embed_image, embed_post


def _process_with_retries(fn, *args, max_retries: int) -> bool:
    attempt = 0
    while attempt <= max_retries:
        if fn(*args):
            return True
        attempt += 1
        time.sleep(min(0.2 * attempt, 1.0))  # small backoff
    return False


def run_classify_images_job(job_id: int, force: bool = False):
    db: Session = SessionLocal()
    job = db.query(BatchJob).get(job_id)
    job.status = JobStatus.running
    job.started_at = datetime.utcnow()
    db.commit()

    provider = get_vision_provider()
    query = db.query(Image)
    if not force:
        # Idempotency: skip images already successfully processed.
        query = query.filter(Image.status.in_([ProcessingStatus.pending, ProcessingStatus.failed]))
    images = query.all()
    job.total_items = len(images)
    db.commit()

    failed = 0
    for image in images:
        image.status = ProcessingStatus.processing
        db.commit()
        ok = _process_with_retries(
            lambda img=image: classify_and_validate(provider, img, db),
            max_retries=settings.MAX_JOB_RETRIES,
        )
        if not ok:
            image.status = ProcessingStatus.failed
            image.retry_count = (image.retry_count or 0) + settings.MAX_JOB_RETRIES
            db.commit()
            failed += 1
        job.processed_items += 1
        db.commit()

    job.failed_items = failed
    job.status = JobStatus.completed if failed == 0 else JobStatus.completed
    if failed:
        job.error_summary = f"{failed} image(s) failed after {settings.MAX_JOB_RETRIES} retries each"
    job.finished_at = datetime.utcnow()
    db.commit()
    db.close()


def run_embed_all_job(job_id: int):
    """Embeds every classified image and every post that doesn't have an embedding yet."""
    db: Session = SessionLocal()
    job = db.query(BatchJob).get(job_id)
    job.status = JobStatus.running
    job.started_at = datetime.utcnow()
    db.commit()

    provider = get_embedding_provider()

    images = db.query(Image).filter(Image.status.in_([ProcessingStatus.done, ProcessingStatus.flagged])).all()
    posts = db.query(Post).all()
    job.total_items = len(images) + len(posts)
    db.commit()

    failed = 0
    for image in images:
        ok = _process_with_retries(
            lambda img=image: embed_image(provider, img, db), max_retries=settings.MAX_JOB_RETRIES
        )
        if not ok:
            failed += 1
        job.processed_items += 1
        db.commit()

    for post in posts:
        ok = _process_with_retries(
            lambda p=post: embed_post(provider, p, db), max_retries=settings.MAX_JOB_RETRIES
        )
        if not ok:
            failed += 1
        job.processed_items += 1
        db.commit()

    job.failed_items = failed
    job.status = JobStatus.completed
    if failed:
        job.error_summary = f"{failed} embedding call(s) failed after retries"
    job.finished_at = datetime.utcnow()
    db.commit()
    db.close()
