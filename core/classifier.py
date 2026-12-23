"""Наивный байесовский классификатор, написанный с нуля."""

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

from .decorators import timed
from .exceptions import EmptyDatasetError, NotFittedError
from .features import FeatureExtractor


@dataclass(frozen=True, slots=True)
class Prediction:
    """Результат классификации.

    scores — логарифмические оценки по всем классам (log P(класс) + Σ log P(признак | класс)).
    known / total — сколько признаков текста знает модель и сколько их всего.
    """

    label: str
    scores: dict[str, float]
    known: int = 0
    total: int = 0

    @property
    def probabilities(self) -> dict[str, float]:
        if not self.scores:
            return {}
        top = max(self.scores.values())
        exps = {label: math.exp(s - top) for label, s in self.scores.items()}
        norm = sum(exps.values())
        return {label: e / norm for label, e in exps.items()}

    @property
    def confidence(self) -> float:
        """Вероятность выбранного класса."""
        return self.probabilities.get(self.label, 0.0)

    @property
    def margin(self) -> float:
        """Разрыв (в логарифмах) между лучшим и вторым классом."""
        ranked = sorted(self.scores.values(), reverse=True)
        return ranked[0] - ranked[1] if len(ranked) > 1 else math.inf

    @property
    def known_ratio(self) -> float:
        return self.known / self.total if self.total else 0.0

    def top(self, k: int = 3) -> list[tuple[str, float]]:
        probs = self.probabilities
        return sorted(probs.items(), key=lambda item: item[1], reverse=True)[:k]

    def __str__(self) -> str:
        return f"{self.label} ({self.confidence:.1%})"


class NaiveBayes:
    """Многоклассовый наивный Байес со сглаживанием Лапласа."""

    def __init__(self, extractor: FeatureExtractor, alpha: float = 1.0) -> None:
        if alpha <= 0:
            raise ValueError("alpha должна быть положительной")
        self.extractor = extractor
        self.alpha = alpha
        self._reset()

    def _reset(self) -> None:
        self._feature_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self._class_docs: Counter[str] = Counter()
        self._class_totals: dict[str, int] = {}
        self._log_priors: dict[str, float] = {}
        self._log_denoms: dict[str, float] = {}
        self._vocab: set[str] = set()

    @timed
    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> Self:
        if len(texts) != len(labels):
            raise ValueError(f"texts и labels разной длины: {len(texts)} != {len(labels)}")
        if not texts:
            raise EmptyDatasetError("Обучающая выборка пуста")
        features_list = [self.extractor(text) for text in texts]
        return self.fit_features(features_list, labels)

    def fit_features(
        self,
        features_list: Sequence[Sequence[str]],
        labels: Sequence[str],
    ) -> Self:
        """Обучает модель на уже извлечённых признаках."""
        if len(features_list) != len(labels):
            raise ValueError(
                f"features_list и labels разной длины: {len(features_list)} != {len(labels)}"
            )
        if not features_list:
            raise EmptyDatasetError("Обучающая выборка пуста")

        self._reset()
        for features, label in zip(features_list, labels):
            self._class_docs[label] += 1
            self._feature_counts[label].update(features)
            self._vocab.update(features)

        total_docs = sum(self._class_docs.values())
        vocab_size = len(self._vocab)
        for label, n_docs in self._class_docs.items():
            class_total = sum(self._feature_counts[label].values())
            self._class_totals[label] = class_total
            self._log_priors[label] = math.log(n_docs / total_docs)
            self._log_denoms[label] = math.log(class_total + self.alpha * vocab_size)

        return self

    def predict(self, text: str) -> Prediction:
        if not self._class_docs:
            raise NotFittedError("Сначала вызовите fit()")
        return self.predict_features(self.extractor(text))

    def predict_features(self, features: Sequence[str]) -> Prediction:
        """Предсказывает класс по готовым признакам."""
        if not self._class_docs:
            raise NotFittedError("Сначала вызовите fit()")

        known = [f for f in features if f in self._vocab]
        scores: dict[str, float] = {}

        for label in self._class_docs:
            log_denom = self._log_denoms[label]
            counts = self._feature_counts[label]
            score = self._log_priors[label]
            for feature in known:
                score += math.log(counts[feature] + self.alpha) - log_denom
            scores[label] = score

        best = max(scores, key=scores.__getitem__)
        return Prediction(best, scores, known=len(known), total=len(features))

    def predict_many(self, texts: Sequence[str]) -> list[Prediction]:
        return [self.predict(text) for text in texts]

    @property
    def classes(self) -> list[str]:
        return sorted(self._class_docs)

    def __len__(self) -> int:
        """Размер словаря признаков."""
        return len(self._vocab)

    def __contains__(self, feature: object) -> bool:
        return feature in self._vocab
