"""Демонстрация: несколько фраз на разных языках."""

from core.config import DEFAULT_ALPHA, DEFAULT_TRAIN_PATH
from core.dataset import load_dataset
from core.language import LanguageDetector
from core.pipeline import ClassificationPipeline
from core.topic import TopicClassifier

PHRASES = [
    "Хочу узнать свой баланс",
    "Картамның қосымшада көрінуін қалай қамтамасыз ете аламын?",
    "Men kartamni qayta faollashtirmoqchiman",
    "Мен картамды қайта белсендіргім келеді",
    "Kartamdagi balansni bilmoqchiman",
]


def main() -> None:
    train = load_dataset(DEFAULT_TRAIN_PATH)
    pipeline = ClassificationPipeline(
        LanguageDetector(alpha=DEFAULT_ALPHA),
        TopicClassifier(alpha=DEFAULT_ALPHA),
    ).fit(train)

    for text in PHRASES:
        result = pipeline.classify(text)
        print(f"\nТекст: {text}")
        print(f"Язык:  {result.language}")
        print(f"Тема:  {result.topic}")


if __name__ == "__main__":
    main()

