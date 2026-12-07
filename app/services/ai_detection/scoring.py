import json
import math
import re
import statistics
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Dict, Optional

from app.services.preprocessing import PreprocessedDocument
from app.services.ai_detection.sentence_analysis import (
    SentenceEstimate,
    analyze_sentences,
)
from app.services.ai_detection.paragraph_analysis import (
    ParagraphEstimate,
    analyze_paragraphs,
)


AI_MODEL_VERSION = "stylometric-deterministic-v1"
MIN_WORD_COUNT = 40
MIN_SENTENCE_COUNT = 3
DISCLAIMER = (
    "AI-likelihood is an advisory heuristic indicator, not proof of AI "
    "authorship or human authorship."
)

_WORD_PATTERN = re.compile(r"[^\W_]+(?:['\u2019][^\W_]+)*", re.UNICODE)
_SENTENCE_ENDING = re.compile(r"[.!?]+(?:$|\s)")


@dataclass(frozen=True)
class AILikelihoodResult:
    status: str
    score: Optional[float]
    percentage: Optional[float]
    band: Optional[str]
    model_version: str
    sentence_estimates: tuple
    paragraph_estimates: tuple
    features: dict
    flagged_sentence_count: int
    flagged_paragraph_count: int
    analyzed_sentence_count: int
    disclaimer: str
    error_message: Optional[str]

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "score": self.score,
            "percentage": self.percentage,
            "band": self.band,
            "model_version": self.model_version,
            "sentence_estimates": [
                estimate.as_dict()
                for estimate in self.sentence_estimates
            ],
            "paragraph_estimates": [
                estimate.as_dict()
                for estimate in self.paragraph_estimates
            ],
            "features": self.features,
            "flagged_sentence_count": self.flagged_sentence_count,
            "flagged_paragraph_count": self.flagged_paragraph_count,
            "analyzed_sentence_count": self.analyzed_sentence_count,
            "disclaimer": self.disclaimer,
            "error_message": self.error_message,
        }


def _clamp(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    if not math.isfinite(value):
        return minimum
    return max(minimum, min(maximum, value))


def _safe_ratio(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return numerator / denominator


def _trigram_repetition(words: list) -> float:
    """Return repeated-trigram occurrences divided by total trigrams."""
    if len(words) < 3:
        return 0.0

    counts = {}
    for index in range(len(words) - 2):
        trigram = tuple(words[index:index + 3])
        counts[trigram] = counts.get(trigram, 0) + 1

    total_trigrams = len(words) - 2
    if total_trigrams <= 0:
        return 0.0

    repeated_trigrams = sum(
        count - 1
        for count in counts.values()
        if count > 1
    )
    return _clamp(repeated_trigrams / total_trigrams)


def _punctuation_consistency(text: str) -> float:
    """
    Measure consistency of sentence-ending punctuation.

    Recognizes punctuation followed by whitespace, end of text, or closing
    quotation marks/brackets.
    """
    if not text or not text.strip():
        return 0.0

    endings = re.findall(
        r"[.!?]+(?=(?:[\"'”’)\]}]+)?(?:\s|$))",
        text,
    )
    if not endings:
        return 0.0

    normalized = [ending[-1] for ending in endings]
    counts = {
        ending: normalized.count(ending)
        for ending in normalized
    }

    return _clamp(max(counts.values()) / len(normalized))


def band_for_score(score: Optional[float]) -> Optional[str]:
    if score is None:
        return None
    if score < 0.34:
        return "low"
    if score < 0.67:
        return "medium"
    return "high"


def detect_ai_likelihood(
    document: PreprocessedDocument,
) -> AILikelihoodResult:
    if not isinstance(document, PreprocessedDocument):
        raise TypeError("document must be a PreprocessedDocument.")

    text = document.original_content
    words = _WORD_PATTERN.findall(text)
    sentences = analyze_sentences(document)
    paragraphs = analyze_paragraphs(document)

    if (
        document.word_count < MIN_WORD_COUNT
        or len(words) < MIN_WORD_COUNT
        or len(sentences) < MIN_SENTENCE_COUNT
    ):
        return AILikelihoodResult(
            status="insufficient_text",
            score=None,
            percentage=None,
            band=None,
            model_version=AI_MODEL_VERSION,
            sentence_estimates=tuple(sentences),
            paragraph_estimates=tuple(paragraphs),
            features={
                "word_count": document.word_count,
                "sentence_count": len(sentences),
                "paragraph_count": len(paragraphs),
            },
            flagged_sentence_count=0,
            flagged_paragraph_count=0,
            analyzed_sentence_count=len(sentences),
            disclaimer=DISCLAIMER,
            error_message=(
                f"At least {MIN_WORD_COUNT} words and "
                f"{MIN_SENTENCE_COUNT} sentences are required."
            ),
        )

    lower_words = [word.lower() for word in words]
    unique_words = len(set(lower_words))
    lexical_diversity = _safe_ratio(unique_words, len(lower_words))

    sentence_lengths = [estimate.word_count for estimate in sentences]
    mean_sentence_length = statistics.fmean(sentence_lengths)
    sentence_variance = (
        statistics.pvariance(sentence_lengths)
        if len(sentence_lengths) > 1
        else 0.0
    )
    sentence_cv = (
        math.sqrt(sentence_variance) / mean_sentence_length
        if mean_sentence_length
        else 0.0
    )
    uniformity = _clamp(1.0 - sentence_cv)

    trigram_repetition = _trigram_repetition(lower_words)
    punctuation_consistency = _punctuation_consistency(text)

    low_diversity_feature = _clamp(1.0 - lexical_diversity)

    score = _clamp(
        (0.30 * uniformity)
        + (0.30 * low_diversity_feature)
        + (0.25 * trigram_repetition)
        + (0.15 * punctuation_consistency)
    )

    flagged_sentences = sum(
        estimate.ai_likelihood >= 0.67
        for estimate in sentences
    )
    flagged_paragraphs = sum(
        estimate.ai_likelihood >= 0.67
        for estimate in paragraphs
    )

    percentage = round(score * 100.0, 2)

    return AILikelihoodResult(
        status="completed",
        score=round(score, 6),
        percentage=percentage,
        band=band_for_score(score),
        model_version=AI_MODEL_VERSION,
        sentence_estimates=tuple(sentences),
        paragraph_estimates=tuple(paragraphs),
        features={
            "word_count": len(lower_words),
            "sentence_count": len(sentences),
            "paragraph_count": len(paragraphs),
            "sentence_length_uniformity": round(uniformity, 6),
            "lexical_diversity": round(lexical_diversity, 6),
            "trigram_repetition": round(trigram_repetition, 6),
            "punctuation_consistency": round(
                punctuation_consistency,
                6,
            ),
            "low_diversity_feature": round(low_diversity_feature, 6),
        },
        flagged_sentence_count=flagged_sentences,
        flagged_paragraph_count=flagged_paragraphs,
        analyzed_sentence_count=len(sentences),
        disclaimer=DISCLAIMER,
        error_message=None,
    )


def ai_detection_db_payload(
    result: AILikelihoodResult,
) -> Dict[str, object]:
    if result.status == "completed":
        ai_status = "completed"
    else:
        ai_status = "unavailable"

    if result.percentage is None:
        percentage = None
    else:
        percentage = Decimal(str(result.percentage)).quantize(
            Decimal("0.01"),
            rounding=ROUND_HALF_UP,
        )

    return {
        "ai_status": ai_status,
        "ai_likelihood_percentage": percentage,
        "ai_model_version": result.model_version,
        "ai_flagged_sentence_count": result.flagged_sentence_count,
        "ai_flagged_paragraph_count": result.flagged_paragraph_count,
        "ai_analyzed_sentence_count": result.analyzed_sentence_count,
        "ai_sentence_results": json.dumps(
            [estimate.as_dict() for estimate in result.sentence_estimates],
            ensure_ascii=False,
        ),
        "ai_paragraph_results": json.dumps(
            [estimate.as_dict() for estimate in result.paragraph_estimates],
            ensure_ascii=False,
        ),
        "ai_error_message": (
            result.error_message[:500]
            if result.error_message is not None
            else None
        ),
    }