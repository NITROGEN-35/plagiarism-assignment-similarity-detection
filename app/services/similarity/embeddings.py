import hashlib
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Optional

import numpy as np


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "main"
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")

_MODEL_LOCK = threading.Lock()
_MODELS = {}


def _load_model(model_name: str, model_revision: str):
    key = (model_name, model_revision)
    with _MODEL_LOCK:
        if key not in _MODELS:
            from sentence_transformers import SentenceTransformer

            _MODELS[key] = SentenceTransformer(
                model_name,
                revision=model_revision,
            )
        return _MODELS[key]


def _sentences(content: str):
    stripped = content.strip()
    if not stripped:
        return []
    return [part for part in SENTENCE_BOUNDARY.split(stripped) if part.strip()]


def _content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


class SentenceEmbeddingService:
    """Load MiniLM once per model revision and cache vectors as `.npy`."""

    def __init__(
        self,
        *,
        cache_dir="storage/embeddings",
        model_name: str = MODEL_NAME,
        model_revision: str = MODEL_REVISION,
        model=None,
    ):
        self.cache_dir = Path(cache_dir)
        self.model_name = model_name
        self.model_revision = model_revision
        self._injected_model = model

    def _model(self):
        if self._injected_model is not None:
            return self._injected_model
        return _load_model(self.model_name, self.model_revision)

    def cache_path(self, content_hash: str) -> Path:
        if (
            len(content_hash) != 64
            or any(
                character not in "0123456789abcdef"
                for character in content_hash.lower()
            )
        ):
            raise ValueError("content_hash must be a SHA-256 hex digest.")

        identity = (
            f"{content_hash.lower()}:{self.model_name}:{self.model_revision}"
        )
        key = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{key}.npy"

    def get_document_embedding(
        self,
        content: str,
        *,
        content_hash: Optional[str] = None,
    ) -> np.ndarray:
        if not isinstance(content, str):
            raise TypeError("content must be a string.")

        digest = content_hash or _content_hash(content)
        path = self.cache_path(digest)

        try:
            cached = np.load(path, allow_pickle=False)
            cached = np.asarray(cached, dtype=np.float32)
            if cached.ndim == 1 and cached.size and np.isfinite(cached).all():
                return cached
        except (OSError, ValueError, EOFError):
            # A corrupt cache is regenerated below.
            pass

        sentences = _sentences(content)
        if not sentences:
            embedding = np.zeros(384, dtype=np.float32)
        else:
            encoded = self._model().encode(
                sentences,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            encoded = np.asarray(encoded, dtype=np.float32)

            if encoded.ndim == 1:
                encoded = encoded.reshape(1, -1)
            if (
                encoded.ndim != 2
                or encoded.shape[0] != len(sentences)
                or encoded.shape[1] == 0
                or not np.isfinite(encoded).all()
            ):
                raise ValueError("The semantic model returned invalid embeddings.")

            embedding = encoded.mean(axis=0)
            norm = float(np.linalg.norm(embedding))
            if norm > 0 and np.isfinite(norm):
                embedding = embedding / norm
            else:
                embedding = np.zeros(encoded.shape[1], dtype=np.float32)
            embedding = np.asarray(embedding, dtype=np.float32)

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                suffix=".npy",
                prefix=".embedding-",
                dir=self.cache_dir,
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                np.save(temporary_file, embedding, allow_pickle=False)
            os.replace(temporary_path, path)
        except Exception:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            raise

        return embedding


def cosine_similarity_safe(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=np.float64).reshape(-1)
    second = np.asarray(second, dtype=np.float64).reshape(-1)

    if first.shape != second.shape:
        raise ValueError("Semantic embeddings have different dimensions.")
    if first.size == 0:
        raise ValueError("Semantic embeddings must not be empty.")
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("Semantic embeddings contain non-finite values.")

    first_norm = float(np.linalg.norm(first))
    second_norm = float(np.linalg.norm(second))
    if first_norm == 0.0 or second_norm == 0.0:
        return 0.0

    score = float(np.dot(first, second) / (first_norm * second_norm))
    if not np.isfinite(score):
        return 0.0
    return min(1.0, max(0.0, score))