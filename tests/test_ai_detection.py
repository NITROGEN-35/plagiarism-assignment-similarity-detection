import json
import math
from decimal import Decimal

from app.services.preprocessing import preprocess_document
from app.services.ai_detection import (
    analyze_document,
    ai_detection_db_payload,
)
from app.services.ai_detection.paragraph_analysis import (
    _ngram_repetition,
    split_paragraphs,
)
from app.services.ai_detection.scoring import (
    _punctuation_consistency,
    _trigram_repetition,
)


def prepare(text):
    return preprocess_document(text, max_extracted_chars=200_000)


def test_short_text_is_insufficient():
    result = analyze_document(prepare("This is too short."))

    assert result.status == "insufficient_text"
    assert result.score is None
    assert result.percentage is None
    assert result.band is None
    assert result.error_message is not None
    assert result.flagged_sentence_count == 0


def test_three_sentences_but_too_few_words_is_insufficient():
    result = analyze_document(
        prepare("One small sentence. Two small sentence. Three small sentence.")
    )
    assert result.status == "insufficient_text"
    assert result.score is None


def test_uniform_repetitive_text_receives_high_likelihood():
    sentence = "The process provides consistent detailed results for every application."
    text = " ".join([sentence] * 12)
    result = analyze_document(prepare(text))

    assert result.status == "completed"
    assert result.score is not None
    assert result.percentage is not None
    assert 0.0 <= result.score <= 1.0
    assert 0.0 <= result.percentage <= 100.0
    assert result.band in {"low", "medium", "high"}
    assert result.score >= 0.67
    assert result.band == "high"


def test_varied_human_like_text_is_not_automatically_high():
    text = (
        "The old observatory stood above the cedar grove. "
        "Before sunrise, Mara sometimes found it difficult to believe "
        "that she had lived in the valley for almost twenty years; yet "
        "the familiar valley road made every trip feel brief. "
        "On windy evenings, foxes crossed the empty football field, "
        "while rain gathered in the gutters and made irregular tapping "
        "sounds. The next morning brought clear air, blue shadows, "
        "and a surprising sense of distance."
    )
    result = analyze_document(prepare(text))

    assert result.status == "completed"
    assert result.score is not None
    assert result.score <= 0.67
    assert result.band in {"low", "medium"}


def test_repeat_runs_are_deterministic():
    text = (
        "The process remains stable. "
        "The process remains stable. "
        "The process remains stable. "
        "The process remains stable. "
        "The process remains stable."
    ) * 3

    first = analyze_document(prepare(text))
    second = analyze_document(prepare(text))

    assert first.status == "completed"
    assert first.score == second.score
    assert first.percentage == second.percentage
    assert first.features == second.features
    assert first.as_dict() == second.as_dict()


def test_score_bounds_across_lengths_and_content():
    texts = [
        "hello " * 50,
        "One short sentence follows another consistent pattern. " * 8,
        (
            "One morning the narrow road curved beside an unfamiliar river. "
            "Another traveler carried a red umbrella through brief rain. "
            "In the evening, the storm exposed quiet streets and distant "
            "streetlights."
            * 3
        ),
    ]

    for text in texts:
        result = analyze_document(prepare(text))
        if result.score is not None:
            assert 0.0 <= result.score <= 1.0
            assert 0.0 <= result.percentage <= 100.0


def test_unique_trigrams_have_zero_repetition():
    words = ["one", "two", "three", "four", "five"]
    assert _trigram_repetition(words) == 0.0
    assert _ngram_repetition(words) == 0.0


def test_repeated_trigrams_increase_repetition():
    unique = ["one", "two", "three", "four", "five", "six"]
    repeated = ["one", "two", "three", "one", "two", "three"]

    unique_score = _trigram_repetition(unique)
    repeated_score = _trigram_repetition(repeated)

    assert repeated_score > unique_score
    assert repeated_score == 1.0 / 4.0


def test_uniformly_repeated_trigram_pattern_has_high_repetition():
    words = ["alpha", "beta", "gamma"] * 10

    score = _trigram_repetition(words)
    assert score > 0.0
    assert score <= 1.0
    assert score == 25.0 / 28.0


def test_consistent_full_stop_punctuation_is_consistent():
    assert _punctuation_consistency(
        "First sentence. Second sentence. Third sentence."
    ) == 1.0


def test_mixed_sentence_punctuation_is_less_consistent():
    mixed = _punctuation_consistency(
        "First sentence. Is it second? It is third!"
    )
    assert 0.0 < mixed < 1.0


def test_no_punctuation_has_zero_punctuation_consistency():
    assert _punctuation_consistency("No punctuation here") == 0.0
    assert _punctuation_consistency("") == 0.0
    assert _punctuation_consistency("   ") == 0.0


def test_sentence_punctuation_before_closing_quotation_is_detected():
    assert _punctuation_consistency(
        'He said, "The project is complete."'
    ) == 1.0


def test_lf_paragraph_segmentation_and_exact_offsets():
    text = "  First line.\n  Second line.\n\nThird paragraph."
    document = prepare(text)
    paragraphs = split_paragraphs(document)

    assert len(paragraphs) == 2
    first_start, first_end, first_text = paragraphs[0]
    second_start, second_end, second_text = paragraphs[1]

    assert text[first_start:first_end] == first_text
    assert first_text == "  First line.\n  Second line."
    assert text[second_start:second_end] == second_text
    assert second_text == "Third paragraph."


def test_crlf_paragraph_segmentation_and_exact_offsets():
    text = "First line.\r\nSecond line.\r\n\r\nThird paragraph."
    document = prepare(text)
    paragraphs = split_paragraphs(document)

    assert len(paragraphs) == 2
    assert paragraphs[0][2] == "First line.\r\nSecond line."
    assert text[paragraphs[0][0]:paragraphs[0][1]] == paragraphs[0][2]
    assert paragraphs[1][2] == "Third paragraph."
    assert text[paragraphs[1][0]:paragraphs[1][1]] == paragraphs[1][2]


def test_mixed_line_endings_and_trailing_blank_lines():
    text = "First line.\r\nSecond line.\n \r\n\nThird line.\r\n"
    document = prepare(text)
    paragraphs = split_paragraphs(document)

    assert len(paragraphs) >= 2
    for start, end, paragraph_text in paragraphs:
        assert paragraph_text == text[start:end]
        assert paragraph_text.strip()


def test_repeated_paragraph_text_is_segmented_not_reconstructed():
    repeated = "Repeated paragraph text."
    text = f"{repeated}\n{repeated}\n\n{repeated}"
    document = prepare(text)
    paragraphs = split_paragraphs(document)

    assert len(paragraphs) == 2
    assert paragraphs[0][2] == f"{repeated}\n{repeated}"
    assert paragraphs[1][2] == repeated
    assert all(text[start:end] == value for start, end, value in paragraphs)


def test_leading_and_trailing_whitespace_do_not_change_offsets():
    text = "   \nLeading text.\n\nTrailing text.   "
    document = prepare(text)
    paragraphs = split_paragraphs(document)

    assert len(paragraphs) == 2
    assert paragraphs[0][2] == "Leading text."
    assert paragraphs[1][2] == "Trailing text.   "
    for start, end, paragraph_text in paragraphs:
        assert text[start:end] == paragraph_text


def test_comma_phrase_paragraph_has_no_length_direct_signal():
    from app.services.ai_detection.paragraph_analysis import (
        _ngram_repetition,
        analyze_paragraphs,
    )

    short_text = "Alpha, beta gamma delta epsilon."
    long_text = "Alpha, " + ("beta gamma delta epsilon " * 20)

    short_estimate = analyze_paragraphs(prepare(short_text))[0]
    long_estimate = analyze_paragraphs(prepare(long_text))[0]

    assert short_estimate.word_count != long_estimate.word_count

    for estimate in (short_estimate, long_estimate):
        import re

        words = [
            word.lower()
            for word in re.findall(
                r"[^\W_]+(?:['\u2019][^\W_]+)*",
                estimate.text,
            )
        ]
        diversity = len(set(words)) / len(words) if words else 0.0
        repetition = _ngram_repetition(words, n=3)
        expected_score = 0.55 * repetition + 0.45 * (1.0 - diversity)

        assert math.isclose(
    estimate.ai_likelihood,
    expected_score,
    rel_tol=0.0,
    abs_tol=1e-12,
)
        assert "paragraph_word_count" in estimate.features
        assert 0.0 <= estimate.ai_likelihood <= 1.0


def test_sentence_and_paragraph_estimates_have_exact_offsets():
    text = (
        "First varied sentence contains several unusual details. "
        "Second sentence wanders somewhere else in meaning.\n\n"
        "A third paragraph starts with another observation."
    ) * 2

    result = analyze_document(prepare(text))
    if result.status != "completed":
        return

    for estimate in result.sentence_estimates:
        assert estimate.start >= 0
        assert estimate.end <= len(text)
        assert estimate.text == text[estimate.start:estimate.end]

    for estimate in result.paragraph_estimates:
        assert estimate.start >= 0
        assert estimate.end <= len(text)
        assert estimate.text == text[estimate.start:estimate.end]


def test_db_payload_completed_result_uses_schema_columns():
    text = (
        "This consistent analytical sentence contains stable structure. "
        "This consistent analytical sentence contains stable structure. "
        "This consistent analytical sentence contains stable structure. "
        "This consistent analytical sentence contains stable structure. "
        "This consistent analytical sentence contains stable structure."
    ) * 2

    result = analyze_document(prepare(text))
    payload = ai_detection_db_payload(result)

    expected_keys = {
        "ai_status",
        "ai_likelihood_percentage",
        "ai_model_version",
        "ai_flagged_sentence_count",
        "ai_flagged_paragraph_count",
        "ai_analyzed_sentence_count",
        "ai_sentence_results",
        "ai_paragraph_results",
        "ai_error_message",
    }
    assert set(payload) == expected_keys
    assert payload["ai_status"] == "completed"
    assert isinstance(payload["ai_likelihood_percentage"], Decimal)
    assert Decimal("0.00") <= payload["ai_likelihood_percentage"] <= Decimal("100.00")
    assert isinstance(payload["ai_sentence_results"], str)
    assert isinstance(payload["ai_paragraph_results"], str)

    json.loads(payload["ai_sentence_results"])
    json.loads(payload["ai_paragraph_results"])


def test_db_payload_insufficient_result_is_unavailable():
    result = analyze_document(prepare("Too short"))
    payload = ai_detection_db_payload(result)

    assert payload["ai_status"] == "unavailable"
    assert payload["ai_likelihood_percentage"] is None
    assert payload["ai_error_message"] is not None
    assert payload["ai_flagged_sentence_count"] == 0
    assert payload["ai_flagged_paragraph_count"] == 0