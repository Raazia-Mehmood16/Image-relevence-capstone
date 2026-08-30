"""
CLI entry point: ingest any new files in data/images/ into the images table,
then run the classify-images batch job and the embed-all batch job, printing
progress and the final cost-log summary. This is what capstone.yaml's `run:`
step points at for a from-scratch demo.

    python scripts/run_batch_job.py            # normal run, skips already-done images
    python scripts/run_batch_job.py --force     # re-classify everything
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.db import SessionLocal
from app.models import Image, ProcessingStatus, BatchJob, JobStatus, CostLogEntry
from app.services.jobs import run_classify_images_job, run_embed_all_job

IMAGES_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "images")


def ingest_new_images(db):
    added = 0
    for fname in sorted(os.listdir(IMAGES_DIR)):
        if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        exists = db.query(Image).filter_by(filename=fname).first()
        if exists:
            continue
        db.add(Image(filename=fname, path=os.path.join(IMAGES_DIR, fname), status=ProcessingStatus.pending))
        added += 1
    db.commit()
    return added


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="re-classify already-done images")
    args = parser.parse_args()

    db = SessionLocal()

    added = ingest_new_images(db)
    print(f"Ingested {added} new image(s).")

    classify_job = BatchJob(job_type="classify_images", status=JobStatus.queued)
    db.add(classify_job)
    db.commit()
    db.refresh(classify_job)
    print(f"Running classify job #{classify_job.id} ...")
    run_classify_images_job(classify_job.id, force=args.force)
    db.refresh(classify_job)
    print(
        f"Classify job #{classify_job.id}: {classify_job.status}, "
        f"{classify_job.processed_items}/{classify_job.total_items} processed, "
        f"{classify_job.failed_items} failed."
    )

    flagged = db.query(Image).filter(Image.status == ProcessingStatus.flagged).count()
    done = db.query(Image).filter(Image.status == ProcessingStatus.done).count()
    print(f"Images done: {done}, flagged low-confidence: {flagged}")

    embed_job = BatchJob(job_type="embed_all", status=JobStatus.queued)
    db.add(embed_job)
    db.commit()
    db.refresh(embed_job)
    print(f"Running embed job #{embed_job.id} ...")
    run_embed_all_job(embed_job.id)
    db.refresh(embed_job)
    print(
        f"Embed job #{embed_job.id}: {embed_job.status}, "
        f"{embed_job.processed_items}/{embed_job.total_items} processed, "
        f"{embed_job.failed_items} failed."
    )

    rows = db.query(CostLogEntry).all()
    total_cost = sum(r.cost_usd for r in rows)
    print(f"Cost log: {len(rows)} calls recorded, total ${total_cost:.4f}")

    db.close()


if __name__ == "__main__":
    main()
