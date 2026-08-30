from app.services.guard import evaluate_candidate
from app.providers.local import embed_text_local


def test_guard_rejects_wolf_on_fox_post():
    post_title = "The Behavior of Red Foxes"
    post_body = "The red fox (Vulpes vulpes) is a highly adaptable animal."
    post_vec = embed_text_local(f"{post_title}. {post_body}")
    wolf_vec = embed_text_local("wolf. A wolf in a natural setting. gray fur wild forest")

    verdict = evaluate_candidate(
        post_title=post_title, post_body=post_body,
        image_subject="wolf", image_category="animal", image_confidence=0.9,
        post_vector=post_vec, image_vector=wolf_vec,
    )
    assert verdict.approved is False
    assert "mismatch" in verdict.reason.lower()
    assert "wolf" in verdict.reason


def test_guard_approves_matching_fox():
    post_title = "The Behavior of Red Foxes"
    post_body = "The red fox (Vulpes vulpes) is a highly adaptable animal."
    post_vec = embed_text_local(f"{post_title}. {post_body}")
    fox_vec = embed_text_local("fox. A fox in a natural setting. orange fur wild forest")

    verdict = evaluate_candidate(
        post_title=post_title, post_body=post_body,
        image_subject="fox", image_category="animal", image_confidence=0.9,
        post_vector=post_vec, image_vector=fox_vec,
    )
    assert verdict.approved is True
    assert verdict.needs_review is False


def test_guard_flags_low_confidence_even_when_matching():
    post_title = "The Behavior of Red Foxes"
    post_body = "The red fox is a highly adaptable animal."
    post_vec = embed_text_local(f"{post_title}. {post_body}")
    fox_vec = embed_text_local("fox. A fox in a natural setting. orange fur wild forest")

    verdict = evaluate_candidate(
        post_title=post_title, post_body=post_body,
        image_subject="fox", image_category="animal", image_confidence=0.4,
        post_vector=post_vec, image_vector=fox_vec,
    )
    assert verdict.approved is True
    assert verdict.needs_review is True


def test_guard_rejects_low_similarity_with_no_named_conflict():
    post_title = "Inside Emperor Penguin Colonies"
    post_body = "Emperor penguins huddle together in colonies of thousands."
    post_vec = embed_text_local(f"{post_title}. {post_body}")
    bear_vec = embed_text_local("bear. A bear in a natural setting. brown fur wild forest")

    verdict = evaluate_candidate(
        post_title=post_title, post_body=post_body,
        image_subject="bear", image_category="animal", image_confidence=0.9,
        post_vector=post_vec, image_vector=bear_vec,
    )
    assert verdict.approved is False
    assert "no confident match" in verdict.reason.lower()
