"""Сквозной пайплайн классификации обращений."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

from .classifier import Prediction
from .dataset import Dataset, Language
from .language import LanguageDetector
from .topic import TopicClassifier


@dataclass(frozen=True, slots=True)
class ClassificationResult:
    text: str
    language: Prediction
    topic: Prediction


class ClassificationPipeline:
    """Объединяет определение языка и классификацию тематики."""

    def __init__(
        self,
        language_detector: LanguageDetector,
        topic_classifier: TopicClassifier,
    ) -> None:
        self.language_detector = language_detector
        self.topic_classifier = topic_classifier

    def classify(self, text: str) -> ClassificationResult:
        language = self.language_detector.detect(text)
        detected_lang = Language(language.label) if language.total > 0 else None
        topic = self.topic_classifier.classify(text, detected_lang)

        return ClassificationResult(
            text=text,
            language=language,
            topic=topic,
        )

    def classify_many(self, texts: Sequence[str]) -> list[ClassificationResult]:
        return [self.classify(text) for text in texts]

    def fit(self, dataset: Dataset) -> Self:
        """Обучает обе модели на одном датасете."""
        self.language_detector.fit_dataset(dataset)
        self.topic_classifier.fit_dataset(dataset)
        return self
