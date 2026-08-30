import math
from typing import List

from sqlalchemy.orm import Session

from app.models import Image, ImageEmbedding, Post, PostEmbedding, CostLogEntry
from app.providers.base import EmbeddingProvider


def cosine_similarity(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def embed_image(provider: EmbeddingProvider, image: Image, db: Session) -> bool:
    text = f"{image.subject}. {image.caption}. {' '.join(image.attributes or [])}"
    try:
        vector, cost = provider.embed(text)
    except Exception as e:
        db.add(CostLogEntry(
            call_type="embedding", provider=provider.name, target_type="image",
            target_id=image.id, cost_usd=0.0, success=False,
        ))
        db.commit()
        return False

    db.add(CostLogEntry(
        call_type="embedding", provider=provider.name, target_type="image",
        target_id=image.id, cost_usd=cost, success=True,
    ))

    existing = db.query(ImageEmbedding).filter_by(image_id=image.id).first()
    if existing:
        existing.vector = vector
        existing.dims = len(vector)
        existing.model_name = provider.name
    else:
        db.add(ImageEmbedding(image_id=image.id, vector=vector, dims=len(vector), model_name=provider.name))
    db.commit()
    return True


def embed_post(provider: EmbeddingProvider, post: Post, db: Session) -> bool:
    text = f"{post.title}. {post.body}"
    try:
        vector, cost = provider.embed(text)
    except Exception:
        db.add(CostLogEntry(
            call_type="embedding", provider=provider.name, target_type="post",
            target_id=post.id, cost_usd=0.0, success=False,
        ))
        db.commit()
        return False

    db.add(CostLogEntry(
        call_type="embedding", provider=provider.name, target_type="post",
        target_id=post.id, cost_usd=cost, success=True,
    ))

    existing = db.query(PostEmbedding).filter_by(post_id=post.id).first()
    if existing:
        existing.vector = vector
        existing.dims = len(vector)
        existing.model_name = provider.name
    else:
        db.add(PostEmbedding(post_id=post.id, vector=vector, dims=len(vector), model_name=provider.name))
    db.commit()
    return True
