"""Оценка сохранённых моделей на фиксированной тестовой выборке."""

from core.config import (
    DEFAULT_LANGUAGE_MODEL_PATH,
    DEFAULT_TEST_PATH,
    DEFAULT_TOPIC_MODEL_PATH,
)
from core.dataset import load_dataset
from core.language import LanguageDetector
from core.model_storage import ModelStorage
from core.pipeline import ClassificationPipeline
from core.topic import TopicClassifier
from evaluation.evaluation import EvaluationResult, ModelEvaluator


def print_report(name: str, result: EvaluationResult) -> None:
    print(f"\n{name}")
    print("-" * 75)
    print(f"Accuracy: {result.accuracy:.3f}")
    for label, values in result.class_metrics.items():
        print(
            f"{label:45} "
            f"P={values['precision']:.3f} "
            f"R={values['recall']:.3f} "
            f"F1={values['f1']:.3f}"
        )
    print("-" * 75)
    print(f"Macro F1: {result.macro_f1:.3f}")


def main() -> None:
    test = load_dataset(DEFAULT_TEST_PATH)
    pipeline = ClassificationPipeline(
        ModelStorage.load(DEFAULT_LANGUAGE_MODEL_PATH, expected_type=LanguageDetector),
        ModelStorage.load(DEFAULT_TOPIC_MODEL_PATH, expected_type=TopicClassifier),
    )

    print(f"Test: {len(test)}")
    results = ModelEvaluator().evaluate_pipeline(pipeline, test)

    print_report("ОПРЕДЕЛЕНИЕ ЯЗЫКА", results["language"])
    print_report("КЛАССИФИКАЦИЯ ТЕМ", results["topic"])


if __name__ == "__main__":
    main()

