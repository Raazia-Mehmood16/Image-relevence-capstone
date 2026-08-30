from app.services.embeddings import cosine_similarity
from app.providers.local import embed_text_local, detect_subject_in_text


def test_cosine_similarity_identical_vectors():
    v = [1.0, 2.0, 3.0]
    assert abs(cosine_similarity(v, v) - 1.0) < 1e-9


def test_cosine_similarity_orthogonal_vectors():
    assert abs(cosine_similarity([1.0, 0.0], [0.0, 1.0])) < 1e-9


def test_synonym_normalization_lands_close_to_common_name():
    v_common = embed_text_local("A red fox in the forest")
    v_scientific = embed_text_local("Vulpes vulpes in the forest")
    v_unrelated = embed_text_local("A gray wolf pack in the forest")

    sim_synonym = cosine_similarity(v_common, v_scientific)
    sim_unrelated = cosine_similarity(v_common, v_unrelated)

    # "red fox" and "Vulpes vulpes" must land closer together than "red fox" vs "wolf"
    assert sim_synonym > sim_unrelated


def test_detect_subject_in_text():
    assert detect_subject_in_text("The Behavior of Red Foxes") == "fox"
    assert detect_subject_in_text("Wolf Pack Dynamics") == "wolf"
    assert detect_subject_in_text("Inside Emperor Penguin Colonies") is None
