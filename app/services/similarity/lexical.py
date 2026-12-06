from math import isfinite

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.services.preprocessing import PreprocessedDocument


def lexical_similarity(
    source: PreprocessedDocument,
    target: PreprocessedDocument,
) -> float:
    """Calculate TF-IDF cosine similarity over normalized document tokens."""
    source_tokens = [word.text for word in source.words]
    target_tokens = [word.text for word in target.words]

    if not source_tokens or not target_tokens:
        return 0.0

    vectorizer = TfidfVectorizer(
        analyzer="word",
        tokenizer=str.split,
        preprocessor=None,
        token_pattern=None,
        lowercase=False,
        stop_words="english",
    )

    try:
        vectors = vectorizer.fit_transform(
            [" ".join(source_tokens), " ".join(target_tokens)]
        )
    except ValueError as exc:
        message = str(exc).lower()
        if "empty vocabulary" in message or "no terms remain" in message:
            return 0.0
        raise

    score = float(cosine_similarity(vectors[0], vectors[1])[0, 0])

    if not isfinite(score):
        return 0.0
    return min(1.0, max(0.0, score))