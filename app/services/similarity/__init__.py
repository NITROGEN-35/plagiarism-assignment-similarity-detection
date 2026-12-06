from app.services.similarity.embeddings import SentenceEmbeddingService
from app.services.similarity.lexical import lexical_similarity
from app.services.similarity.scoring import (
    SimilarityResult,
    compare_documents,
    match_insert_payload,
    weighted_score,
)
from app.services.similarity.shingles import (
    PhraseMatch,
    ShingleOverlap,
    find_phrase_overlaps,
)

__all__ = [
    "PhraseMatch",
    "SentenceEmbeddingService",
    "ShingleOverlap",
    "SimilarityResult",
    "compare_documents",
    "find_phrase_overlaps",
    "lexical_similarity",
    "match_insert_payload",
    "weighted_score",
]