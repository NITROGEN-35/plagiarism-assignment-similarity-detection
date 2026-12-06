import json
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from math import isfinite
from typing import Optional

from app.services.preprocessing import PreprocessedDocument
from app.services.similarity.embeddings import (
    SentenceEmbeddingService,
    cosine_similarity_safe,
)
from app.services.similarity.lexical import lexical_similarity
from app.services.similarity.shingles import ShingleOverlap, find_phrase_overlaps


@dataclass(frozen=True)
class SimilarityResult:
    lexical_score: float
    semantic_score: Optional[float]
    combined_score: Optional[float]
    semantic_status: str
    analysis_method: str
    semantic_error: Optional[str]
    phrase_overlap: ShingleOverlap


def _valid_score(score: float, name: str) -> float:
    score = float(score)
    if not isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(f"{name} must be a finite value between 0 and 1.")
    return score


def weighted_score(lexical_score: float, semantic_score: float) -> float:
    lexical_score = _valid_score(lexical_score, "lexical_score")
    semantic_score = _valid_score(semantic_score, "semantic_score")
    return min(1.0, max(0.0, 0.60 * lexical_score + 0.40 * semantic_score))


def compare_documents(
    submission: PreprocessedDocument,
    matched: PreprocessedDocument,
    *,
    embedding_service=None,
    shingle_k: int = 5,
) -> SimilarityResult:
    lexical = lexical_similarity(submission, matched)
    phrase_overlap = find_phrase_overlaps(
        submission,
        matched,
        k=shingle_k,
    )
    service = (
        embedding_service
        if embedding_service is not None
        else SentenceEmbeddingService()
    )

    try:
        submission_embedding = service.get_document_embedding(
            submission.original_content
        )
        matched_embedding = service.get_document_embedding(
            matched.original_content
        )
        semantic = cosine_similarity_safe(
            submission_embedding,
            matched_embedding,
        )
    except Exception as exc:
        return SimilarityResult(
            lexical_score=lexical,
            semantic_score=None,
            combined_score=None,
            semantic_status="unavailable",
            analysis_method="lexical_only",
            semantic_error=f"{type(exc).__name__}: {exc}",
            phrase_overlap=phrase_overlap,
        )

    return SimilarityResult(
        lexical_score=lexical,
        semantic_score=semantic,
        combined_score=weighted_score(lexical, semantic),
        semantic_status="available",
        analysis_method="lexical_semantic",
        semantic_error=None,
        phrase_overlap=phrase_overlap,
    )


def _decimal_score(score: Optional[float]) -> Optional[Decimal]:
    if score is None:
        return None
    return Decimal(str(score)).quantize(
        Decimal("0.000001"),
        rounding=ROUND_HALF_UP,
    )


def match_insert_payload(
    result: SimilarityResult,
    *,
    check_id: int,
    matched_document_id: int,
    rank_position: int,
) -> dict:
    """
    Create insert-ready values matching the current `matches` schema.

    That schema requires `overall_score NOT NULL`. A lexical-only result has
    no combined score and must not be represented as a normal match row.
    Persisting it requires a separate application-level persistence decision;
    this helper rejects it rather than substituting the lexical score.
    """
    if result.semantic_status != "available" or result.combined_score is None:
        raise ValueError(
            "Cannot create a match row without an available combined score."
        )

    for name, value in (
        ("check_id", check_id),
        ("matched_document_id", matched_document_id),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")

    if (
        isinstance(rank_position, bool)
        or not isinstance(rank_position, int)
        or not 1 <= rank_position <= 65535
    ):
        raise ValueError("rank_position must be between 1 and 65535.")

    overlap = result.phrase_overlap
    matched_phrases = [match.as_dict() for match in overlap.matches]
    spans_submission = [
        {"start": match.submission_start, "end": match.submission_end}
        for match in overlap.matches
    ]
    spans_matched = [
        {"start": match.matched_start, "end": match.matched_end}
        for match in overlap.matches
    ]

    return {
        "check_id": check_id,
        "matched_document_id": matched_document_id,
        "rank_position": rank_position,
        "lexical_score": _decimal_score(result.lexical_score),
        "semantic_score": _decimal_score(result.semantic_score),
        "overall_score": _decimal_score(result.combined_score),
        "overlap_submission": _decimal_score(overlap.overlap_submission),
        "overlap_matched": _decimal_score(overlap.overlap_matched),
        "matched_phrases": json.dumps(matched_phrases, ensure_ascii=False),
        "spans_submission": json.dumps(spans_submission),
        "spans_matched": json.dumps(spans_matched),
    }