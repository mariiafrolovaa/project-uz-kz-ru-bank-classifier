"""Определение языка и письма: ru, uz-cyrl, uz-latn, kk-cyrl, kk-latn."""

from collections.abc import Sequence
from typing import Self

from .classifier import NaiveBayes, Prediction
from .config import DEFAULT_ALPHA
from .dataset import Dataset
from .features import CharNgramExtractor


class LanguageDetector(NaiveBayes):
    """Наивный Байес на символьных n-граммах, обученный на пяти метках языка."""

    def __init__(self, n_max: int = 3, alpha: float = DEFAULT_ALPHA) -> None:
        super().__init__(CharNgramExtractor(1, n_max), alpha)

    def fit_dataset(self, dataset: Dataset) -> Self:
        return self.fit(dataset.texts, dataset.languages)

    def detect(self, text: str) -> Prediction:
        return self.predict(text)

    def detect_many(self, texts: Sequence[str]) -> list[Prediction]:
        return self.predict_many(texts)
