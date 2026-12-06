import re
import unicodedata
from dataclasses import dataclass, field
from typing import List

from app.services.extraction import ExtractedTextLimitError, WORD_PATTERN


WHITESPACE_PATTERN = re.compile(r"\s+")


@dataclass(frozen=True)
class CharacterOffset:
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class NormalizedWord:
    text: str
    start: int
    end: int

    def as_dict(self):
        return {"text": self.text, "start": self.start, "end": self.end}


@dataclass(frozen=True)
class NormalizedSegment:
    text: str
    start: int
    end: int

    def as_dict(self):
        return {"text": self.text, "start": self.start, "end": self.end}


@dataclass
class PreprocessedDocument:
    original_content: str
    normalized_content: str
    word_count: int
    words: List[NormalizedWord] = field(default_factory=list)
    segments: List[NormalizedSegment] = field(default_factory=list)
    offsets: List[CharacterOffset] = field(default_factory=list)


def preprocess_document(
    content: str,
    *,
    max_extracted_chars: int,
) -> PreprocessedDocument:
    if not isinstance(content, str):
        raise TypeError("content must be a string.")
    if not content or not content.strip():
        raise ValueError("content must not be empty.")
    if len(content) > max_extracted_chars:
        raise ExtractedTextLimitError(
            f"Extracted text exceeds the maximum of "
            f"{max_extracted_chars} characters."
        )

    segments = []
    normalized_segments = []
    offsets = []
    cursor = 0

    for whitespace in WHITESPACE_PATTERN.finditer(content):
        if cursor < whitespace.start():
            start, end = cursor, whitespace.start()
            original_segment = content[start:end]
            normalized_segment = unicodedata.normalize(
                "NFKC", original_segment
            ).casefold()

            normalized_segments.append(normalized_segment)
            segments.append(
                NormalizedSegment(
                    text=normalized_segment,
                    start=start,
                    end=end,
                )
            )
            offsets.append(
                CharacterOffset(start=start, end=end, text=original_segment)
            )
        cursor = whitespace.end()

    if cursor < len(content):
        start, end = cursor, len(content)
        original_segment = content[start:end]
        normalized_segment = unicodedata.normalize(
            "NFKC", original_segment
        ).casefold()

        normalized_segments.append(normalized_segment)
        segments.append(
            NormalizedSegment(
                text=normalized_segment,
                start=start,
                end=end,
            )
        )
        offsets.append(
            CharacterOffset(start=start, end=end, text=original_segment)
        )

    words = [
        NormalizedWord(
            text=unicodedata.normalize("NFKC", match.group(0)).casefold(),
            start=match.start(),
            end=match.end(),
        )
        for match in WORD_PATTERN.finditer(content)
    ]

    return PreprocessedDocument(
        original_content=content,
        normalized_content=" ".join(normalized_segments),
        word_count=len(words),
        words=words,
        segments=segments,
        offsets=offsets,
    )