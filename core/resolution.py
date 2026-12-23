"""Превращает предсказания моделей в структурированный ответ для пользователя."""

from collections.abc import Sequence
from dataclasses import dataclass

from .classifier import Prediction


def common_prefix(paths: Sequence[str]) -> str:
    """Общее начало путей по сегментам: «а/б/в» и «а/б/г» дают «а/б»."""
    if not paths:
        return ""
    prefix: list[str] = []
    for segments in zip(*(path.split("/") for path in paths)):
        if len(set(segments)) != 1:
            break
        prefix.append(segments[0])
    return "/".join(prefix)


@dataclass(frozen=True, slots=True)
class LanguageResult:
    label: str
    unknown: bool
    confidence: float

    def __str__(self) -> str:
        if self.unknown:
            return "не определён"
        return f"{self.label} ({self.confidence:.0%})"


@dataclass(frozen=True, slots=True)
class TopicResult:
    path: str  # полный путь, его начало или "" (если тема не определена)
    partial: bool  # True: подтема не уточнена
    unknown: bool  # True: в тексте нет знакомых модели слов
    confidence: float

    def matches(self, gold: str) -> bool:
        """Проверяет точное или иерархическое совпадение с эталонным путём."""
        if self.unknown or not self.path:
            return False
        if not self.partial:
            return self.path == gold
        return gold == self.path or gold.startswith(f"{self.path}/")

    def __str__(self) -> str:
        if self.unknown:
            return "не распознано (в тексте нет слов, знакомых модели)"
        if not self.path:
            return "тема не определена"
        if self.partial:
            return f"{self.path} (подтема не уточнена)"
        return self.path


def resolve_language(prediction: Prediction, min_confidence: float = 0.0) -> LanguageResult:
    if prediction.total == 0 or prediction.confidence < min_confidence:
        return LanguageResult("", True, prediction.confidence)
    return LanguageResult(prediction.label, False, prediction.confidence)


def resolve_topic(
    prediction: Prediction,
    threshold: float,
    top_k: int = 3,
) -> TopicResult:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold должен быть в диапазоне [0.0, 1.0]")
    if top_k < 1:
        raise ValueError("top_k должен быть >= 1")

    if prediction.known == 0:
        return TopicResult("", False, True, prediction.confidence)

    if prediction.confidence >= threshold:
        return TopicResult(prediction.label, False, False, prediction.confidence)

    best_paths = [label for label, _ in prediction.top(top_k)]
    prefix = common_prefix(best_paths)
    return TopicResult(prefix, bool(prefix), False, prediction.confidence)
