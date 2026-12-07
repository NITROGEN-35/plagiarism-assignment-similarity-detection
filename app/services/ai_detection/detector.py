from app.services.preprocessing import PreprocessedDocument
from app.services.ai_detection.scoring import (
    AILikelihoodResult,
    ai_detection_db_payload,
    band_for_score,
    detect_ai_likelihood,
)


def analyze_document(document: PreprocessedDocument) -> AILikelihoodResult:
    return detect_ai_likelihood(document)


def get_ai_likelihood_db_payload(
    document: PreprocessedDocument,
) -> dict:
    return ai_detection_db_payload(analyze_document(document))