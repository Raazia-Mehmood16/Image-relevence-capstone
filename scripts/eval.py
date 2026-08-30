"""
Runs the labeled eval set (data/eval_set.json) against the live matching engine
and prints top-1 precision -- Section 7 / Probe 5. For posts with a real
expected subject, "correct" means the top guard-approved suggestion's subject
matches. For posts with expected_subject=null (no matching image exists in the
corpus), "correct" means the system reported no confident match at all --
getting the refusal right counts just as much as getting a match right.

    python scripts/eval.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.db import SessionLocal
from app.models import Post
from app.services.matching import rank_images_for_post

EVAL_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "eval_set.json")


def main():
    with open(EVAL_PATH) as f:
        eval_set = json.load(f)

    db = SessionLocal()
    correct = 0
    rows = []

    for item in eval_set:
        post = db.query(Post).filter_by(slug=item["post_slug"]).first()
        if not post:
            print(f"WARNING: post '{item['post_slug']}' not found, skipping")
            continue

        suggestions = rank_images_for_post(db, post)
        top_approved = next((s for s in suggestions if s.guard_approved), None)
        expected = item["expected_subject"]

        if expected is None:
            is_correct = top_approved is None
            got = "no confident match" if top_approved is None else f"suggested image #{top_approved.image_id}"
        else:
            is_correct = top_approved is not None and top_approved.image.subject == expected
            got = top_approved.image.subject if top_approved else "no confident match"

        correct += int(is_correct)
        rows.append((post.slug, expected or "(none expected)", got, "PASS" if is_correct else "FAIL"))

    precision = correct / len(rows) if rows else 0.0

    print(f"{'post_slug':<22} {'expected':<16} {'got':<24} result")
    print("-" * 80)
    for slug, expected, got, result in rows:
        print(f"{slug:<22} {expected:<16} {got:<24} {result}")
    print("-" * 80)
    print(f"Top-1 precision: {correct}/{len(rows)} = {precision:.2%}")

    db.close()
    return precision


if __name__ == "__main__":
    main()
