from typing import List, Optional

from sqlalchemy.orm import Session

from app.models import Image, ImageEmbedding, Post, PostEmbedding, Suggestion, ProcessingStatus
from app.services.embeddings import cosine_similarity
from app.services import guard as guard_service


def rank_images_for_post(db: Session, post: Post, top_k: int = 5,
                          force_candidate_id: Optional[int] = None) -> List[Suggestion]:
    """Ranks all processed images against a post by embedding similarity, runs
    every candidate through the mismatch guard, and persists Suggestion rows.
    Returns suggestions ordered by similarity, best first.

    force_candidate_id: if set, that single image is evaluated regardless of its
    rank -- this is the reproduction path for Probe 3 ("force the wolf as a
    candidate for the fox post") without needing to fabricate ranking data.
    """
    post_emb = db.query(PostEmbedding).filter_by(post_id=post.id).first()
    if not post_emb:
        raise ValueError(f"Post {post.id} has no embedding yet -- run the embed-posts job first")

    query = (
        db.query(Image, ImageEmbedding)
        .join(ImageEmbedding, ImageEmbedding.image_id == Image.id)
        .filter(Image.status.in_([ProcessingStatus.done, ProcessingStatus.flagged]))
    )
    if force_candidate_id is not None:
        query = query.filter(Image.id == force_candidate_id)

    scored = []
    for image, img_emb in query.all():
        similarity = cosine_similarity(post_emb.vector, img_emb.vector)
        scored.append((similarity, image))
    scored.sort(key=lambda t: t[0], reverse=True)

    # clear old suggestions for this post so re-ranking doesn't accumulate stale rows
    if force_candidate_id is None:
        db.query(Suggestion).filter_by(post_id=post.id).delete()
    else:
        db.query(Suggestion).filter_by(post_id=post.id, image_id=force_candidate_id).delete()
    db.commit()

    results = []
    for rank, (similarity, image) in enumerate(scored[:top_k], start=1):
        img_emb = db.query(ImageEmbedding).filter_by(image_id=image.id).first()
        verdict = guard_service.evaluate_candidate(
            post_title=post.title, post_body=post.body,
            image_subject=image.subject, image_category=image.category,
            image_confidence=image.confidence,
            post_vector=post_emb.vector, image_vector=img_emb.vector,
        )
        suggestion = Suggestion(
            post_id=post.id, image_id=image.id,
            similarity=verdict.similarity, rank=rank,
            guard_approved=verdict.approved, guard_reason=verdict.reason,
        )
        db.add(suggestion)
        results.append(suggestion)
    db.commit()
    for s in results:
        db.refresh(s)
    return results
