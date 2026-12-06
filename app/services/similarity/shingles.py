import re
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from typing import Dict, List, Set, Tuple

from app.services.preprocessing import PreprocessedDocument


PARAGRAPH_BREAK = re.compile(r"(?:\r\n|\n|\r)[ \t]*(?:\r\n|\n|\r)")


@dataclass(frozen=True)
class PhraseMatch:
    phrase: str
    submission_text: str
    matched_text: str
    submission_start: int
    submission_end: int
    matched_start: int
    matched_end: int
    match_type: str = "exact_shingle"
    score: float = 1.0

    def as_dict(self):
        return {
            "match_type": self.match_type,
            "phrase": self.phrase,
            "normalized_phrase": self.phrase,
            "submission_text": self.submission_text,
            "matched_text": self.matched_text,
            "score": self.score,
            "submission_start": self.submission_start,
            "submission_end": self.submission_end,
            "matched_start": self.matched_start,
            "matched_end": self.matched_end,
        }


@dataclass(frozen=True)
class ShingleOverlap:
    matches: List[PhraseMatch]
    overlap_submission: float
    overlap_matched: float


def _is_boundary(gap: str) -> bool:
    return (
        any(character in gap for character in "/;|.!?")
        or bool(PARAGRAPH_BREAK.search(gap))
    )


def _shingles(
    document: PreprocessedDocument,
    k: int,
) -> Dict[Tuple[str, ...], List[Tuple[int, int]]]:
    """
    Return shingles from uninterrupted phrase runs.

    Sentence-ending punctuation, blank-line paragraph breaks, and explicit
    separators (`/`, `;`, `|`) split runs. Ordinary whitespace and commas
    remain within a run.
    """
    found = defaultdict(list)
    words = document.words
    run_start = 0

    def add_run(run_end: int) -> None:
        for start_index in range(run_start, run_end - k + 1):
            window = words[start_index:start_index + k]
            phrase = tuple(word.text for word in window)
            found[phrase].append((start_index, start_index + k - 1))

    for word_index in range(1, len(words)):
        previous_word = words[word_index - 1]
        current_word = words[word_index]
        gap = document.original_content[
            previous_word.end:current_word.start
        ]

        if _is_boundary(gap):
            add_run(word_index)
            run_start = word_index

    add_run(len(words))
    return found


def find_phrase_overlaps(
    submission: PreprocessedDocument,
    matched: PreprocessedDocument,
    *,
    k: int = 5,
) -> ShingleOverlap:
    """
    Return exact-shingle evidence independently from lexical similarity.

    Repeated occurrences are paired one-to-one in document order per phrase.
    This bounds repeated-match output to the less-repetitive side's occurrence
    count, rather than producing a Cartesian product.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer.")

    submission_shingles = _shingles(submission, k)
    matched_shingles = _shingles(matched, k)

    matches = []
    submission_token_indices: Set[int] = set()
    matched_token_indices: Set[int] = set()

    shared_phrases = sorted(
        submission_shingles.keys() & matched_shingles.keys()
    )
    for phrase in shared_phrases:
        source_occurrences = submission_shingles[phrase]
        target_occurrences = matched_shingles[phrase]

        for (source_first, source_last), (target_first, target_last) in zip(
            source_occurrences,
            target_occurrences,
        ):
            source_start = submission.words[source_first].start
            source_end = submission.words[source_last].end
            target_start = matched.words[target_first].start
            target_end = matched.words[target_last].end

            matches.append(
                PhraseMatch(
                    phrase=" ".join(phrase),
                    submission_text=submission.original_content[
                        source_start:source_end
                    ],
                    matched_text=matched.original_content[
                        target_start:target_end
                    ],
                    submission_start=source_start,
                    submission_end=source_end,
                    matched_start=target_start,
                    matched_end=target_end,
                )
            )
            submission_token_indices.update(
                range(source_first, source_last + 1)
            )
            matched_token_indices.update(
                range(target_first, target_last + 1)
            )

    matches.sort(
        key=lambda item: (
            item.submission_start,
            item.matched_start,
            item.phrase,
        )
    )

    submission_count = len(submission.words)
    matched_count = len(matched.words)
    submission_overlap = (
        len(submission_token_indices) / submission_count
        if submission_count
        else 0.0
    )
    matched_overlap = (
        len(matched_token_indices) / matched_count
        if matched_count
        else 0.0
    )

    if not isfinite(submission_overlap):
        submission_overlap = 0.0
    if not isfinite(matched_overlap):
        matched_overlap = 0.0

    return ShingleOverlap(
        matches=matches,
        overlap_submission=min(1.0, max(0.0, submission_overlap)),
        overlap_matched=min(1.0, max(0.0, matched_overlap)),
    )