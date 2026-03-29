"""Text vectorisers that turn item and query text into feature matrices."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, Protocol, TypeAlias

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from hybrid_recsys.exceptions import ConfigurationError, InvalidInputError, ModelNotReadyError

# scipy ships no type information, so ``csr_matrix`` is ``Any`` for mypy.
FeatureMatrix: TypeAlias = "csr_matrix | np.ndarray"

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_WHITESPACE_RE = re.compile(r"\s+")


def basic_preprocess(text: str) -> str:
    """Lower-case, drop URLs and punctuation, and collapse whitespace."""
    text = (text or "").lower()
    text = _URL_RE.sub(" ", text)
    text = _NON_ALNUM_RE.sub(" ", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def _fit_tfidf(tfidf: TfidfVectorizer, texts: list[str]) -> Any:
    """Fit ``tfidf`` and return the matrix.

    A corpus made only of stop words ("Only one") leaves scikit-learn with an empty
    vocabulary. Retry once without stop-word removal so tiny or unusual catalogues
    still work; if there is still nothing to learn from, say so clearly.
    """
    try:
        return tfidf.fit_transform(texts)
    except ValueError as exc:
        if "empty vocabulary" not in str(exc):
            raise
    tfidf.set_params(stop_words=None)
    try:
        return tfidf.fit_transform(texts)
    except ValueError as exc:
        raise InvalidInputError(
            "The opportunity texts contain no usable words; add titles or descriptions."
        ) from exc


class TextNormalizer(Protocol):
    def __call__(self, text: str) -> str: ...


class Vectorizer(ABC):
    """Common interface: fit on a corpus, then transform new texts into the same space."""

    @abstractmethod
    def fit_transform(self, corpus: Sequence[str]) -> FeatureMatrix:
        """Fit on ``corpus`` and return its feature matrix."""

    @abstractmethod
    def transform(self, texts: Sequence[str]) -> FeatureMatrix:
        """Vectorise ``texts`` in the space learned by :meth:`fit_transform`."""


class TfidfVectorizerModel(Vectorizer):
    """Primary vectoriser for content-based filtering: TF-IDF."""

    def __init__(
        self,
        *,
        max_features: int = 20000,
        ngram_range: tuple[int, int] = (1, 2),
        stop_words: str = "english",
        normalizer: TextNormalizer = basic_preprocess,
    ) -> None:
        self._normalizer = normalizer
        self._tfidf = TfidfVectorizer(
            ngram_range=ngram_range,
            max_features=max_features,
            stop_words=stop_words,
            preprocessor=self._normalizer,
        )
        self._fitted = False

    def fit_transform(self, corpus: Sequence[str]) -> csr_matrix:
        matrix = _fit_tfidf(self._tfidf, list(corpus))
        self._fitted = True
        return matrix.tocsr()

    def transform(self, texts: Sequence[str]) -> csr_matrix:
        if not self._fitted:
            raise ModelNotReadyError("Vectorizer is not fitted.")
        return self._tfidf.transform(list(texts)).tocsr()

    @property
    def feature_names(self) -> list[str]:
        return [str(name) for name in self._tfidf.get_feature_names_out()]


class TfidfSvdVectorizerModel(Vectorizer):
    """Secondary vectoriser for analysis: TF-IDF followed by truncated SVD.

    Whether SVD is applied is decided once, at fit time, from the *corpus* size. The
    previous version re-decided it from the number of texts in every ``transform``
    call, so a single query came back in the full TF-IDF space while the corpus
    was in the reduced one.
    """

    def __init__(
        self,
        *,
        max_features: int = 20000,
        n_components: int = 128,
        normalizer: TextNormalizer = basic_preprocess,
        random_state: int = 42,
    ) -> None:
        self._tfidf = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=max_features,
            stop_words="english",
            preprocessor=normalizer,
        )
        self._svd = TruncatedSVD(n_components=n_components, random_state=random_state)
        self._fitted = False
        # True when the corpus was large enough to reduce; otherwise raw TF-IDF is used.
        self._reduce = False

    def fit_transform(self, corpus: Sequence[str]) -> np.ndarray:
        tfidf = _fit_tfidf(self._tfidf, list(corpus))
        n_samples, n_features = tfidf.shape
        self._reduce = n_samples > 2 and n_features > self._svd.n_components
        vectors = self._svd.fit_transform(tfidf) if self._reduce else tfidf.toarray()
        self._fitted = True
        return np.asarray(vectors, dtype=np.float32)

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        if not self._fitted:
            raise ModelNotReadyError("Vectorizer is not fitted.")
        tfidf = self._tfidf.transform(list(texts))
        vectors = self._svd.transform(tfidf) if self._reduce else tfidf.toarray()
        return np.asarray(vectors, dtype=np.float32)


class SbertVectorizerModel(Vectorizer):
    """Secondary vectoriser for analysis: Sentence-BERT embeddings (optional extra)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ConfigurationError(
                    "The SBERT vectorizer needs `sentence-transformers`. "
                    'Install it with: pip install -e ".[sbert]"'
                ) from exc
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def fit_transform(self, corpus: Sequence[str]) -> np.ndarray:
        return self._encode(corpus)

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts)

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        embeddings = self._get_model().encode(list(texts), normalize_embeddings=True)
        return np.asarray(embeddings, dtype=np.float32)
