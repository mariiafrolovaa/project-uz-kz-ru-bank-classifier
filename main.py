"""CLI-интерфейс классификатора обращений."""

from core.config import (
    DEFAULT_ALPHA,
    DEFAULT_DATASET_PATH,
    DEFAULT_LANGUAGE_MODEL_PATH,
    DEFAULT_TOPIC_MODEL_PATH,
    DEFAULT_TOPIC_THRESHOLD,
)
from core.dataset import load_dataset
from core.exceptions import ClassifierError, ModelStorageError
from core.language import LanguageDetector
from core.model_storage import ModelStorage
from core.pipeline import ClassificationPipeline
from core.resolution import resolve_language, resolve_topic
from core.topic import TopicClassifier

EXIT_COMMANDS = frozenset({"exit", "quit", "q"})


def load_or_train_pipeline() -> ClassificationPipeline:
    try:
        language_detector = ModelStorage.load(
            DEFAULT_LANGUAGE_MODEL_PATH,
            expected_type=LanguageDetector,
        )
        topic_classifier = ModelStorage.load(
            DEFAULT_TOPIC_MODEL_PATH,
            expected_type=TopicClassifier,
        )
        return ClassificationPipeline(language_detector, topic_classifier)
    except ModelStorageError:
        dataset = load_dataset(DEFAULT_DATASET_PATH)
        pipeline = ClassificationPipeline(
            LanguageDetector(alpha=DEFAULT_ALPHA),
            TopicClassifier(alpha=DEFAULT_ALPHA),
        ).fit(dataset)
        ModelStorage.save(pipeline.language_detector, DEFAULT_LANGUAGE_MODEL_PATH)
        ModelStorage.save(pipeline.topic_classifier, DEFAULT_TOPIC_MODEL_PATH)
        return pipeline


def run_cli(
    pipeline: ClassificationPipeline,
    threshold: float = DEFAULT_TOPIC_THRESHOLD,
) -> None:
    print("Классификатор обращений запущен!")
    print("Введите exit для выхода.\n")

    while True:
        try:
            text = input("Обращение: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nРабота завершена.")
            break

        if text.lower() in EXIT_COMMANDS:
            print("Работа завершена.")
            break

        if not text:
            continue

        try:
            result = pipeline.classify(text)
        except ClassifierError as error:
            print(f"Ошибка: {error}\n")
            continue

        lang_result = resolve_language(result.language)
        topic_result = resolve_topic(result.topic, threshold)

        print(f"\nЯзык: {lang_result}")
        print(f"Тема: {topic_result}")
        if not topic_result.unknown:
            print(f"Уверенность темы: {topic_result.confidence:.0%}")
        print("-" * 50)


def main() -> None:
    pipeline = load_or_train_pipeline()
    run_cli(pipeline)


if __name__ == "__main__":
    main()

