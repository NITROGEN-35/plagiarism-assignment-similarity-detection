import re
import statistics
from dataclasses import dataclass
from typing import List

from app.services.preprocessing import PreprocessedDocument


_SENTENCE_PATTERN = re.compile(r"[^.!?]+(?:[.!?]+|$)")
_WORD_PATTERN = re.compile(r"[^\W_]+(?:['\u2019][^\W_]+)*", re.UNICODE)


@dataclass(frozen=True)
class SentenceEstimate:
    start: int
    end: int
    text: str
    word_count: int
    ai_likelihood: float
    features: dict

    def as_dict(self) -> dict:
        return {
            "start": self.start,
            "end": self.end,
            "text": self.text,
            "word_count": self.word_count,
            "ai_likelihood": round(self.ai_likelihood, 6),
            "features": self.features,
        }


def split_sentences(document: PreprocessedDocument) -> List[tuple[int, int, str]]:
    sentences = []
    text = document.original_content

    for match in _SENTENCE_PATTERN.finditer(text):
        start = match.start()
        end = match.end()
        sentence = text[start:end].strip()

        if not sentence:
            continue

        absolute_start = start + (match.group(0).find(sentence))
        absolute_end = absolute_start + len(sentence)
        if _WORD_PATTERN.search(sentence):
            sentences.append((absolute_start, absolute_end, sentence))

    return sentences


def analyze_sentences(document: PreprocessedDocument) -> List[SentenceEstimate]:
    sentence_spans = split_sentences(document)
    if not sentence_spans:
        return []

    lengths = [
        len(_WORD_PATTERN.findall(sentence))
        for _, _, sentence in sentence_spans
    ]

    mean_length = statistics.fmean(lengths) if lengths else 0.0
    length_variance = (
        statistics.pvariance(lengths) if len(lengths) > 1 else 0.0
    )
    length_std = length_variance ** 0.5
    length_cv = length_std / mean_length if mean_length else 0.0
    uniformity = max(0.0, min(1.0, 1.0 - length_cv))

    estimates = []
    for (start, end, text), word_count in zip(sentence_spans, lengths):
        type_count = len(set(_WORD_PATTERN.findall(text.lower())))
        diversity = type_count / word_count if word_count else 0.0
        regularity_penalty = uniformity * 0.55
        diversity_penalty = max(0.0, 0.75 - diversity) * 0.45
        score = max(
            0.0,
            min(1.0, regularity_penalty + diversity_penalty),
        )

        estimates.append(
            SentenceEstimate(
                start=start,
                end=end,
                text=text,
                word_count=word_count,
                ai_likelihood=score,
                features={
                    "sentence_length": word_count,
                    "length_uniformity": round(uniformity, 6),
                    "lexical_diversity": round(diversity, 6),
                },
            )
        )

    return estimates