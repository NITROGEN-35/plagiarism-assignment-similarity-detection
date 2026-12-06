import hashlib
import json
import re

import numpy as np
import pytest

from app.services.preprocessing import preprocess_document
from app.services.similarity.embeddings import (
    SentenceEmbeddingService,
    cosine_similarity_safe,
)
from app.services.similarity.lexical import lexical_similarity
from app.services.similarity.scoring import (
    compare_documents,
    match_insert_payload,
    weighted_score,
)
from app.services.similarity.shingles import find_phrase_overlaps


def prepare(text):
    return preprocess_document(text, max_extracted_chars=200_000)


class StubEmbedder:
    def __init__(self, vectors=None, failure=None, invalid_shape=None):
        self.vectors = vectors or {}
        self.failure = failure
        self.invalid_shape = invalid_shape
        self.calls = []

    def encode(self, sentences, **kwargs):
        self.calls.append(list(sentences))
        if self.failure:
            raise self.failure
        if self.invalid_shape is not None:
            return np.ones(self.invalid_shape, dtype=np.float32)

        rows = []
        for sentence in sentences:
            if sentence in self.vectors:
                rows.append(self.vectors[sentence])
                continue

            vector = np.zeros(32, dtype=np.float32)
            for token in re.findall(r"\w+", sentence.casefold()):
                vector[sum(map(ord, token)) % len(vector)] += 1
            rows.append(vector)

        return np.asarray(rows, dtype=np.float32)


def test_identical_texts_have_perfect_scores(tmp_path):
    text = "The same document contains several useful words."
    source = prepare(text)
    target = prepare(text)
    service = SentenceEmbeddingService(
        cache_dir=tmp_path,
        model=StubEmbedder(),
    )

    result = compare_documents(source, target, embedding_service=service)

    assert result.lexical_score == pytest.approx(1.0)
    assert result.semantic_score == pytest.approx(1.0)
    assert result.combined_score == pytest.approx(1.0)


def test_paraphrased_texts_produce_separate_scores(tmp_path):
    source = prepare("The quick brown fox jumps over the lazy dog.")
    target = prepare("A fast brown fox leaps above a sleepy dog.")
    result = compare_documents(
        source,
        target,
        embedding_service=SentenceEmbeddingService(
            cache_dir=tmp_path,
            model=StubEmbedder(),
        ),
    )

    assert 0.0 < result.lexical_score < 1.0
    assert result.semantic_status == "available"
    assert result.semantic_score is not None
    assert result.combined_score is not None
    assert result.phrase_overlap.matches == []


def test_unrelated_texts_have_zero_lexical_similarity(tmp_path):
    source = prepare("Astronomy studies distant galaxies and stars.")
    target = prepare("Cooking requires vegetables, pans, and spices.")
    result = compare_documents(
        source,
        target,
        embedding_service=SentenceEmbeddingService(
            cache_dir=tmp_path,
            model=StubEmbedder(),
        ),
    )

    assert result.lexical_score == pytest.approx(0.0)
    assert result.semantic_status == "available"
    assert result.combined_score == pytest.approx(
        0.40 * result.semantic_score
    )


def test_common_stop_words_do_not_create_false_lexical_overlap():
    source = prepare("the and apple")
    target = prepare("the and banana")

    assert lexical_similarity(source, target) == 0.0


def test_documents_containing_only_stop_words_return_zero():
    source = prepare("the and of")
    target = prepare("the or but")

    assert lexical_similarity(source, target) == 0.0


def test_single_word_and_single_sentence_inputs(tmp_path):
    source = prepare("Hello")
    target = prepare("Hello")
    result = compare_documents(
        source,
        target,
        embedding_service=SentenceEmbeddingService(
            cache_dir=tmp_path,
            model=StubEmbedder(),
        ),
    )

    assert result.lexical_score == pytest.approx(1.0)
    assert result.semantic_score == pytest.approx(1.0)
    assert result.combined_score == pytest.approx(1.0)


def test_empty_and_whitespace_service_inputs(tmp_path):
    with pytest.raises(ValueError, match="must not be empty"):
        prepare(" \t\n ")

    punctuation = prepare("!!!")
    assert lexical_similarity(punctuation, punctuation) == 0.0
    assert find_phrase_overlaps(punctuation, punctuation).matches == []

    service = SentenceEmbeddingService(
        cache_dir=tmp_path,
        model=StubEmbedder(),
    )
    empty_embedding = service.get_document_embedding(" \t ")
    assert empty_embedding.shape == (384,)
    assert np.isfinite(empty_embedding).all()
    assert np.count_nonzero(empty_embedding) == 0


def test_zero_vector_cosine_similarity_is_safe():
    assert cosine_similarity_safe(
        np.zeros(3),
        np.asarray([1.0, 0.0, 0.0]),
    ) == 0.0
    assert cosine_similarity_safe(np.zeros(3), np.zeros(3)) == 0.0


def test_invalid_embedding_dimensions_are_rejected():
    with pytest.raises(ValueError, match="different dimensions"):
        cosine_similarity_safe(np.ones(3), np.ones(2))


def test_model_output_with_invalid_dimensions_returns_lexical_only(tmp_path):
    result = compare_documents(
        prepare("First document sentence."),
        prepare("Second document sentence."),
        embedding_service=SentenceEmbeddingService(
            cache_dir=tmp_path,
            model=StubEmbedder(invalid_shape=(2, 0)),
        ),
    )

    assert result.analysis_method == "lexical_only"
    assert result.semantic_status == "unavailable"
    assert result.semantic_score is None
    assert result.combined_score is None
    assert "invalid embeddings" in result.semantic_error


def test_shingle_matches_keep_original_offsets_and_text(tmp_path):
    source_text = "Before, alpha beta gamma delta epsilon zeta after."
    target_text = "Other words alpha beta gamma delta epsilon zeta ending."
    source = prepare(source_text)
    target = prepare(target_text)

    overlap = find_phrase_overlaps(source, target)
    result = compare_documents(
        source,
        target,
        embedding_service=SentenceEmbeddingService(
            cache_dir=tmp_path,
            model=StubEmbedder(),
        ),
    )

    evidence = overlap.matches[0]
    assert source_text[evidence.submission_start:evidence.submission_end] == (
        evidence.submission_text
    )
    assert target_text[evidence.matched_start:evidence.matched_end] == (
        evidence.matched_text
    )
    assert evidence.phrase == "alpha beta gamma delta epsilon"
    assert evidence.match_type == "exact_shingle"
    assert evidence.score == 1.0

    assert result.lexical_score == pytest.approx(
        lexical_similarity(source, target)
    )
    assert overlap.overlap_submission > 0
    assert overlap.overlap_matched > 0


def test_case_and_unicode_normalization_preserve_original_phrase_offsets():
    source_text = "Été ﬁve Straße marker alpha"
    target_text = "été FIVE STRASSE marker ALPHA"
    source = prepare(source_text)
    target = prepare(target_text)

    overlap = find_phrase_overlaps(source, target, k=5)
    assert len(overlap.matches) == 1

    evidence = overlap.matches[0]
    assert source_text[evidence.submission_start:evidence.submission_end] == (
        "Été ﬁve Straße marker alpha"
    )
    assert target_text[evidence.matched_start:evidence.matched_end] == (
        "été FIVE STRASSE marker ALPHA"
    )
    assert evidence.phrase == "été five strasse marker alpha"
    assert evidence.submission_text != evidence.phrase


def test_repeated_shingles_are_paired_one_to_one_in_order():
    block = "alpha beta gamma delta epsilon"
    source_text = f"{block} / {block} / {block}"
    target_text = f"{block} / {block}"
    source = prepare(source_text)
    target = prepare(target_text)

    overlap = find_phrase_overlaps(source, target, k=5)

    assert len(overlap.matches) == 2
    assert [
        source_text[item.submission_start:item.submission_end]
        for item in overlap.matches
    ] == [block, block]
    assert [
        target_text[item.matched_start:item.matched_end]
        for item in overlap.matches
    ] == [block, block]
    assert (
        overlap.matches[0].submission_start
        < overlap.matches[1].submission_start
    )
    assert (
        overlap.matches[0].matched_start
        < overlap.matches[1].matched_start
    )


def adjacent_gap(text, left_token, right_token):
    document = prepare(text)
    words = document.words
    left = next(word for word in words if word.text == left_token)
    right = next(
        word for word in words
        if word.text == right_token and word.start > left.start
    )
    assert left.end <= right.start
    return document.original_content[left.end:right.start]


@pytest.mark.parametrize(
    ("text", "left", "right", "expected_gap"),
    [
        ("alpha beta / gamma delta epsilon", "beta", "gamma", " / "),
        ("alpha beta gamma. delta epsilon", "gamma", "delta", ". "),
        ("alpha beta\n\ngamma delta epsilon", "beta", "gamma", "\n\n"),
    ],
)
def test_preprocessing_offsets_expose_actual_boundary_gaps(
    text,
    left,
    right,
    expected_gap,
):
    assert adjacent_gap(text, left, right) == expected_gap


@pytest.mark.parametrize(
    ("source_text", "target_text"),
    [
        (
            "alpha beta / gamma delta epsilon",
            "alpha beta gamma delta epsilon",
        ),
        (
            "alpha beta gamma. delta epsilon",
            "alpha beta gamma delta epsilon",
        ),
        (
            "alpha beta\n\ngamma delta epsilon",
            "alpha beta gamma delta epsilon",
        ),
    ],
)
def test_shingles_do_not_cross_slash_sentence_or_paragraph_boundaries(
    source_text,
    target_text,
):
    overlap = find_phrase_overlaps(
        prepare(source_text),
        prepare(target_text),
    )

    assert overlap.matches == []


def test_valid_phrase_with_commas_keeps_exact_original_offsets():
    source_text = "alpha, beta gamma, delta epsilon"
    target_text = "alpha beta gamma delta epsilon"

    overlap = find_phrase_overlaps(
        prepare(source_text),
        prepare(target_text),
    )

    assert len(overlap.matches) == 1
    evidence = overlap.matches[0]
    assert source_text[evidence.submission_start:evidence.submission_end] == (
        "alpha, beta gamma, delta epsilon"
    )
    assert target_text[evidence.matched_start:evidence.matched_end] == (
        "alpha beta gamma delta epsilon"
    )


def test_shingle_k_is_configurable_and_validated():
    source = prepare("one two three four")
    target = prepare("one two three four")

    assert find_phrase_overlaps(source, target, k=4).matches
    assert not find_phrase_overlaps(source, target, k=5).matches

    with pytest.raises(ValueError):
        find_phrase_overlaps(source, target, k=0)


def test_embedding_cache_hit_and_miss(tmp_path):
    embedder = StubEmbedder()
    service = SentenceEmbeddingService(
        cache_dir=tmp_path,
        model_name="test-model",
        model_revision="revision-1",
        model=embedder,
    )

    first_content = "Cache me once."
    first = service.get_document_embedding(first_content)
    cached = service.get_document_embedding(first_content)
    service.get_document_embedding("A different document.")

    assert np.array_equal(first, cached)
    assert len(embedder.calls) == 2
    assert len(list(tmp_path.glob("*.npy"))) == 2


def test_corrupt_npy_cache_is_recomputed(tmp_path):
    text = "Recover this embedding."
    embedder = StubEmbedder()
    service = SentenceEmbeddingService(
        cache_dir=tmp_path,
        model=embedder,
    )
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    cache_path = service.cache_path(digest)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(b"not a valid npy file")

    embedding = service.get_document_embedding(text)

    assert embedding.ndim == 1
    assert np.isfinite(embedding).all()
    assert len(embedder.calls) == 1
    recovered = np.load(cache_path, allow_pickle=False)
    assert np.array_equal(embedding, recovered)


def test_model_revision_is_part_of_cache_identity(tmp_path):
    digest = hashlib.sha256(b"same content").hexdigest()
    first = SentenceEmbeddingService(
        cache_dir=tmp_path,
        model_name="same-model",
        model_revision="revision-1",
        model=StubEmbedder(),
    )
    second = SentenceEmbeddingService(
        cache_dir=tmp_path,
        model_name="same-model",
        model_revision="revision-2",
        model=StubEmbedder(),
    )

    assert first.cache_path(digest) != second.cache_path(digest)


def test_semantic_failure_returns_structured_lexical_only_result(tmp_path):
    result = compare_documents(
        prepare("Some source text"),
        prepare("Some target text"),
        embedding_service=SentenceEmbeddingService(
            cache_dir=tmp_path,
            model=StubEmbedder(
                failure=RuntimeError("model unavailable")
            ),
        ),
    )

    assert 0.0 <= result.lexical_score <= 1.0
    assert result.semantic_score is None
    assert result.combined_score is None
    assert result.semantic_status == "unavailable"
    assert result.analysis_method == "lexical_only"
    assert "model unavailable" in result.semantic_error

    with pytest.raises(ValueError, match="without an available combined score"):
        match_insert_payload(
            result,
            check_id=1,
            matched_document_id=2,
            rank_position=1,
        )


def test_weighted_score_uses_exact_60_40_formula():
    assert weighted_score(0.25, 0.75) == pytest.approx(0.45)
    assert weighted_score(0.0, 1.0) == pytest.approx(0.4)
    assert weighted_score(1.0, 1.0) == pytest.approx(1.0)


def test_match_payload_matches_schema_and_includes_phrase_evidence(tmp_path):
    source = prepare("alpha beta gamma delta epsilon zeta")
    target = prepare("alpha beta gamma delta epsilon zeta")
    result = compare_documents(
        source,
        target,
        embedding_service=SentenceEmbeddingService(
            cache_dir=tmp_path,
            model=StubEmbedder(),
        ),
    )

    payload = match_insert_payload(
        result,
        check_id=4,
        matched_document_id=9,
        rank_position=1,
    )

    assert set(payload) == {
        "check_id",
        "matched_document_id",
        "rank_position",
        "lexical_score",
        "semantic_score",
        "overall_score",
        "overlap_submission",
        "overlap_matched",
        "matched_phrases",
        "spans_submission",
        "spans_matched",
    }

    phrase = json.loads(payload["matched_phrases"])[0]
    assert phrase["match_type"] == "exact_shingle"
    assert phrase["phrase"] == "alpha beta gamma delta epsilon"
    assert phrase["submission_text"] == "alpha beta gamma delta epsilon"
    assert phrase["matched_text"] == "alpha beta gamma delta epsilon"
    assert phrase["score"] == 1.0