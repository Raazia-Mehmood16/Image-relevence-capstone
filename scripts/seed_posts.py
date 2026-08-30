"""Seeds sample blog posts and writes data/eval_set.json (the labeled eval set,
Section 7: "take 10 or more posts and mark the one correct image/expected
outcome for each post"). Includes posts with no good image in the corpus, so
the guard's "no confident match" path is exercised honestly, not just the
happy path.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.db import SessionLocal
from app.models import Post

POSTS = [
    ("red-fox-behavior", "The Behavior of Red Foxes",
     "The red fox (Vulpes vulpes) is a highly adaptable animal found across forests, "
     "grasslands, and even cities. This post explores fox hunting behavior and territory.",
     "fox"),
    ("fox-in-folklore", "The Fox in Folklore Around the World",
     "From Aesop's fables to Japanese kitsune myths, the fox appears again and again as "
     "a symbol of cunning. We trace how different cultures depict this animal.",
     "fox"),
    ("wolf-pack-dynamics", "Understanding Wolf Pack Dynamics",
     "Gray wolves live and hunt in tightly organized packs. This article covers wolf "
     "social structure, communication, and territory size.",
     "wolf"),
    ("wolf-conservation", "Wolf Conservation Efforts in North America",
     "Decades of reintroduction programs have brought the wolf back to parts of its "
     "former range. Here's what conservationists are tracking this year.",
     "wolf"),
    ("dog-training-basics", "Dog Training Basics for New Owners",
     "Bringing home a new dog? This guide covers the fundamentals of positive "
     "reinforcement training for a happy, well-behaved companion.",
     "dog"),
    ("dog-breeds-guide", "A Guide to Popular Dog Breeds",
     "From retrievers to terriers, the domestic dog comes in an enormous range of "
     "shapes and temperaments. We break down a few popular breeds.",
     "dog"),
    ("bear-hibernation", "How Bears Prepare for Hibernation",
     "Every autumn, the bear enters a period of intense feeding before settling in "
     "for winter. This post explains the biology behind hibernation.",
     "bear"),
    ("bear-safety-tips", "Bear Safety Tips for Hikers",
     "Encountering a bear on the trail is rare but worth preparing for. Here's how to "
     "store food and react safely in bear country.",
     "bear"),
    ("deer-migration", "The Seasonal Migration Patterns of Deer",
     "As temperatures drop, deer populations shift toward lower elevations. This post "
     "covers what drives white-tailed deer migration each year.",
     "deer"),
    ("deer-in-suburbs", "Why Deer Are Thriving in Suburban Areas",
     "Suburban gardens have become an unexpected haven for deer. We look at the "
     "ecological reasons behind this shift.",
     "deer"),
    ("penguin-colonies", "Inside Emperor Penguin Colonies",
     "Emperor penguins huddle together in colonies of thousands to survive Antarctic "
     "winters. This post explores their remarkable social behavior.",
     None),  # no penguin images in this corpus -- should yield "no confident match"
    ("elephant-memory", "The Truth About Elephant Memory",
     "Elephants are famous for long memories, but what does the science actually show "
     "about how they recall migration routes and social bonds?",
     None),  # no elephant images either
]


def main():
    db = SessionLocal()
    eval_set = []
    for slug, title, body, expected_subject in POSTS:
        existing = db.query(Post).filter_by(slug=slug).first()
        if not existing:
            db.add(Post(slug=slug, title=title, body=body))
        eval_set.append({"post_slug": slug, "expected_subject": expected_subject})
    db.commit()
    db.close()

    eval_path = os.path.join(os.path.dirname(__file__), "..", "data", "eval_set.json")
    with open(eval_path, "w") as f:
        json.dump(eval_set, f, indent=2)

    print(f"Seeded {len(POSTS)} posts. Eval set written to {eval_path}")


if __name__ == "__main__":
    main()
