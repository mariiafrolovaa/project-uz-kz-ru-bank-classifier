"""Классификация обращений по тематике."""

from collections.abc import Sequence
from typing import Self

from .classifier import NaiveBayes, Prediction
from .config import DEFAULT_ALPHA
from .dataset import Dataset, Language
from .features import FeatureExtractor, LanguageAwareNgramExtractor, WordExtractor


class TopicClassifier:
    """Единая модель тематической классификации для разных языков."""

    def __init__(
        self,
        alpha: float = DEFAULT_ALPHA,
        extractor: FeatureExtractor | LanguageAwareNgramExtractor | None = None,
    ) -> None:
        self.extractor = extractor if extractor is not None else WordExtractor()
        base_extractor = (
            self.extractor if isinstance(self.extractor, FeatureExtractor) else WordExtractor()
        )
        self.model = NaiveBayes(base_extractor, alpha)

    def _extract(self, text: str, language: Language | None = None) -> list[str]:
        if isinstance(self.extractor, LanguageAwareNgramExtractor):
            if language is None:
                raise ValueError("Для LanguageAwareNgramExtractor требуется указать language")
            return self.extractor(text, language)
        return self.extractor(text)

    def fit_dataset(self, dataset: Dataset) -> Self:
        if isinstance(self.extractor, LanguageAwareNgramExtractor):
            features = [self.extractor(ex.text, ex.lang) for ex in dataset]
            self.model.fit_features(features, dataset.paths)
        else:
            self.model.fit(dataset.texts, dataset.paths)
        return self

    def classify(self, text: str, language: Language | None = None) -> Prediction:
        if isinstance(self.extractor, LanguageAwareNgramExtractor):
            return self.model.predict_features(self._extract(text, language))
        return self.model.predict(text)

    def classify_many(
        self,
        texts: Sequence[str],
        languages: Sequence[Language] | None = None,
    ) -> list[Prediction]:
        if languages is not None:
            if len(texts) != len(languages):
                raise ValueError("Длины texts и languages должны совпадать")
            return [self.classify(text, lang) for text, lang in zip(texts, languages)]
        return [self.classify(text) for text in texts]
