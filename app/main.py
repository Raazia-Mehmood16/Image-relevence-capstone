from datetime import datetime
from typing import List, Optional

from fastapi import FastAPI, Depends, HTTPException, BackgroundTasks
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from app.db import Base, engine, get_db
from app.models import (
    Image, Post, Suggestion, SuggestionStatus, BatchJob, JobStatus, CostLogEntry, ProcessingStatus
)
from app.schemas import PostImagesResponse, SuggestionOut, ReviewAction
from app.services.matching import rank_images_for_post
from app.services.jobs import run_classify_images_job, run_embed_all_job

app = FastAPI(title="AI Image Understanding & Content Matching Engine")

# Schema is owned by Alembic (alembic/versions/) -- run `alembic upgrade head`
# before starting the app. No create_all() here on purpose: two independent
# schema-creation paths is how you get "table already exists" drift.


@app.exception_handler(RequestValidationError)
async def validation_handler(request, exc):
    # Requirement: bad input -> clean 4xx, never a 500.
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


@app.get("/health")
def health():
    return {"status": "ok"}


# ---------------------------------------------------------------- Jobs -----

@app.post("/jobs/classify-images")
def start_classify_job(background_tasks: BackgroundTasks, force: bool = False, db: Session = Depends(get_db)):
    job = BatchJob(job_type="classify_images", status=JobStatus.queued)
    db.add(job)
    db.commit()
    db.refresh(job)
    background_tasks.add_task(run_classify_images_job, job.id, force)
    return {"job_id": job.id, "status": job.status}


@app.post("/jobs/embed-all")
def start_embed_job(background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    job = BatchJob(job_type="embed_all", status=JobStatus.queued)
    db.add(job)
    db.commit()
    db.refresh(job)
    background_tasks.add_task(run_embed_all_job, job.id)
    return {"job_id": job.id, "status": job.status}


@app.get("/jobs/{job_id}")
def get_job(job_id: int, db: Session = Depends(get_db)):
    job = db.query(BatchJob).get(job_id)
    if not job:
        raise HTTPException(404, "job not found")
    return {
        "id": job.id, "job_type": job.job_type, "status": job.status,
        "total_items": job.total_items, "processed_items": job.processed_items,
        "failed_items": job.failed_items, "error_summary": job.error_summary,
        "started_at": job.started_at, "finished_at": job.finished_at,
    }


# --------------------------------------------------------------- Images ----

@app.get("/images")
def list_images(status: Optional[str] = None, db: Session = Depends(get_db)):
    q = db.query(Image)
    if status:
        q = q.filter(Image.status == status)
    images = q.all()
    return [
        {
            "id": i.id, "filename": i.filename, "subject": i.subject, "category": i.category,
            "attributes": i.attributes, "caption": i.caption, "confidence": i.confidence,
            "status": i.status, "last_error": i.last_error,
        }
        for i in images
    ]


# --------------------------------------------------------------- Posts -----

@app.get("/posts/{post_id}/images", response_model=PostImagesResponse)
def get_post_images(post_id: int, force_candidate_id: Optional[int] = None,
                     db: Session = Depends(get_db)):
    post = db.query(Post).get(post_id)
    if not post:
        raise HTTPException(404, "post not found")

    try:
        suggestions = rank_images_for_post(db, post, force_candidate_id=force_candidate_id)
    except ValueError as e:
        raise HTTPException(400, str(e))

    out = []
    for s in suggestions:
        img = db.query(Image).get(s.image_id)
        out.append(SuggestionOut(
            suggestion_id=s.id, image_id=img.id, filename=img.filename,
            subject=img.subject, category=img.category, caption=img.caption,
            confidence=img.confidence, similarity=s.similarity, rank=s.rank,
            guard_approved=s.guard_approved, guard_reason=s.guard_reason,
            review_status=s.review_status,
        ))

    top_approved = next((s for s in out if s.guard_approved), None)
    return PostImagesResponse(
        post_id=post.id, post_title=post.title,
        has_confident_match=top_approved is not None,
        top_suggestion=top_approved, candidates=out,
    )


# ---------------------------------------------------------- Suggestions ----

@app.get("/suggestions", response_model=List[SuggestionOut])
def list_suggestions(status: Optional[str] = None, db: Session = Depends(get_db)):
    q = db.query(Suggestion)
    if status:
        q = q.filter(Suggestion.review_status == status)
    out = []
    for s in q.all():
        img = db.query(Image).get(s.image_id)
        out.append(SuggestionOut(
            suggestion_id=s.id, image_id=img.id, filename=img.filename,
            subject=img.subject, category=img.category, caption=img.caption,
            confidence=img.confidence, similarity=s.similarity, rank=s.rank,
            guard_approved=s.guard_approved, guard_reason=s.guard_reason,
            review_status=s.review_status,
        ))
    return out


@app.post("/suggestions/{suggestion_id}/approve")
def approve_suggestion(suggestion_id: int, action: ReviewAction = ReviewAction(), db: Session = Depends(get_db)):
    s = db.query(Suggestion).get(suggestion_id)
    if not s:
        raise HTTPException(404, "suggestion not found")
    s.review_status = SuggestionStatus.approved
    s.reviewed_at = datetime.utcnow()
    db.commit()
    return {"suggestion_id": s.id, "review_status": s.review_status}


@app.post("/suggestions/{suggestion_id}/reject")
def reject_suggestion(suggestion_id: int, action: ReviewAction = ReviewAction(), db: Session = Depends(get_db)):
    s = db.query(Suggestion).get(suggestion_id)
    if not s:
        raise HTTPException(404, "suggestion not found")
    s.review_status = SuggestionStatus.rejected
    s.reviewed_at = datetime.utcnow()
    db.commit()
    return {"suggestion_id": s.id, "review_status": s.review_status}


# ------------------------------------------------------------- Cost log ----

@app.get("/cost-log/summary")
def cost_summary(db: Session = Depends(get_db)):
    rows = db.query(CostLogEntry).all()
    total = sum(r.cost_usd for r in rows)
    by_type = {}
    for r in rows:
        by_type.setdefault(r.call_type, {"count": 0, "cost_usd": 0.0, "failures": 0})
        by_type[r.call_type]["count"] += 1
        by_type[r.call_type]["cost_usd"] += r.cost_usd
        if not r.success:
            by_type[r.call_type]["failures"] += 1
    return {"total_calls": len(rows), "total_cost_usd": round(total, 6), "by_type": by_type}
