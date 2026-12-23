"""Обучает и сохраняет модели языка и тематики."""

import argparse

from core.config import (
    DEFAULT_ALPHA,
    DEFAULT_DATASET_PATH,
    DEFAULT_LANGUAGE_MODEL_PATH,
    DEFAULT_TOPIC_MODEL_PATH,
    DEFAULT_TRAIN_PATH,
)
from core.dataset import load_dataset
from core.language import LanguageDetector
from core.model_storage import ModelStorage
from core.topic import TopicClassifier


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение моделей классификации")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Обучать на полном dataset.csv вместо train.csv",
    )
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    args = parser.parse_args()

    source_path = DEFAULT_DATASET_PATH if args.full else DEFAULT_TRAIN_PATH
    dataset = load_dataset(source_path)

    print(f"Источник данных: {source_path.name} ({len(dataset)} примеров)")

    language_detector = LanguageDetector(alpha=args.alpha).fit_dataset(dataset)
    topic_classifier = TopicClassifier(alpha=args.alpha).fit_dataset(dataset)

    ModelStorage.save(language_detector, DEFAULT_LANGUAGE_MODEL_PATH)
    ModelStorage.save(topic_classifier, DEFAULT_TOPIC_MODEL_PATH)

    print("Модели успешно обучены и сохранены.")
    print(f"Язык: {DEFAULT_LANGUAGE_MODEL_PATH}")
    print(f"Темы: {DEFAULT_TOPIC_MODEL_PATH}")


if __name__ == "__main__":
    main()

