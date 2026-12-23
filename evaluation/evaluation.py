"""Высокоуровневая оценка пайплайна классификации."""

from dataclasses import dataclass

from core.dataset import Dataset
from core.language import LanguageDetector
from core.pipeline import ClassificationPipeline
from core.topic import TopicClassifier

from .metrics import accuracy_score, macro_f1_score, precision_recall_f1


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    accuracy: float
    macro_f1: float
    class_metrics: dict[str, dict[str, float]]


class ModelEvaluator:
    def evaluate_pipeline(
        self,
        pipeline: ClassificationPipeline,
        test_dataset: Dataset,
    ) -> dict[str, EvaluationResult]:
        predictions = pipeline.classify_many(test_dataset.texts)

        true_languages = test_dataset.languages
        pred_languages = [p.language.label for p in predictions]

        true_topics = test_dataset.paths
        pred_topics = [p.topic.label for p in predictions]

        return {
            "language": EvaluationResult(
                accuracy=accuracy_score(true_languages, pred_languages),
                macro_f1=macro_f1_score(true_languages, pred_languages),
                class_metrics=precision_recall_f1(true_languages, pred_languages),
            ),
            "topic": EvaluationResult(
                accuracy=accuracy_score(true_topics, pred_topics),
                macro_f1=macro_f1_score(true_topics, pred_topics),
                class_metrics=precision_recall_f1(true_topics, pred_topics),
            ),
        }

    def evaluate(self, dataset: Dataset, test_ratio: float = 0.2) -> dict[str, EvaluationResult]:
        train, test = dataset.split(test_ratio=test_ratio)
        pipeline = ClassificationPipeline(
            language_detector=LanguageDetector(),
            topic_classifier=TopicClassifier(),
        ).fit(train)
        return self.evaluate_pipeline(pipeline, test)
