import re
from dataclasses import dataclass
from typing import Iterable, List

from app.services.preprocessing import PreprocessedDocument


_WORD_PATTERN = re.compile(r"[^\W_]+(?:['\u2019][^\W_]+)*", re.UNICODE)


@dataclass(frozen=True)
class ParagraphEstimate:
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


def split_paragraphs(document: PreprocessedDocument) -> List[tuple[int, int, str]]:
    """
    Split blank-line-delimited paragraphs while retaining exact offsets.

    LF and CRLF are supported. Consecutive non-empty lines belong to the same
    paragraph. A line containing only whitespace is a paragraph separator.
    """
    text = document.original_content
    paragraphs = []
    current_start = None
    current_end = None
    offset = 0

    for line in text.splitlines(keepends=True):
        line_start = offset
        line_end = offset + len(line)
        offset = line_end

        content = line
        if content.endswith("\r\n"):
            content = content[:-2]
        elif content.endswith("\n") or content.endswith("\r"):
            content = content[:-1]

        if content.strip():
            if current_start is None:
                current_start = line_start
            current_end = line_end - (len(line) - len(content))
        else:
            if current_start is not None and current_end is not None:
                if _WORD_PATTERN.search(text[current_start:current_end]):
                    paragraphs.append(
                        (current_start, current_end,
                         text[current_start:current_end])
                    )
            current_start = None
            current_end = None

    if current_start is not None and current_end is not None:
        if _WORD_PATTERN.search(text[current_start:current_end]):
            paragraphs.append(
                (current_start, current_end,
                 text[current_start:current_end])
            )

    return paragraphs


def _ngram_repetition(tokens: Iterable[str], n: int = 3) -> float:
    tokens = list(tokens)
    if len(tokens) < n:
        return 0.0

    gram_count = {}
    total = len(tokens) - n + 1
    for index in range(total):
        gram = tuple(tokens[index:index + n])
        gram_count[gram] = gram_count.get(gram, 0) + 1

    repeated = sum(
        count - 1
        for count in gram_count.values()
        if count > 1
    )
    return max(0.0, min(1.0, repeated / total if total else 0.0))


def analyze_paragraphs(
    document: PreprocessedDocument,
) -> List[ParagraphEstimate]:
    estimates = []

    for start, end, text in split_paragraphs(document):
        words = [word.lower() for word in _WORD_PATTERN.findall(text)]
        word_count = len(words)

        unique_words = len(set(words))
        diversity = unique_words / word_count if word_count else 0.0
        repetition = _ngram_repetition(words, n=3)

        repetition_signal = repetition
        diversity_signal = max(0.0, min(1.0, 1.0 - diversity))

        score = max(
            0.0,
            min(
                1.0,
                (0.55 * repetition_signal)
                + (0.45 * diversity_signal),
            ),
        )

        estimates.append(
            ParagraphEstimate(
                start=start,
                end=end,
                text=text,
                word_count=word_count,
                ai_likelihood=score,
                features={
                    "lexical_diversity": round(diversity, 6),
                    "trigram_repetition": round(repetition, 6),
                    "paragraph_word_count": word_count,
                },
            )
        )

    return estimates