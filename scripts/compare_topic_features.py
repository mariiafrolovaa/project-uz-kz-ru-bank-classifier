"""Сравнение наборов признаков для тематической модели."""

from core.classifier import NaiveBayes
from core.config import DEFAULT_TEST_PATH, DEFAULT_TRAIN_PATH
from core.dataset import Dataset, load_dataset
from core.features import FeatureExtractor, WordExtractor, WordNgramExtractor
from evaluation.metrics import accuracy_score, macro_f1_score


def evaluate_model(
    name: str,
    extractor: FeatureExtractor,
    train: Dataset,
    test: Dataset,
) -> list[str]:
    model = NaiveBayes(extractor, alpha=1.0).fit(train.texts, train.paths)
    predictions = [p.label for p in model.predict_many(test.texts)]

    accuracy = accuracy_score(test.paths, predictions)
    macro_f1 = macro_f1_score(test.paths, predictions)

    print(f"\n{name}")
    print("-" * 70)
    print(f"Accuracy: {accuracy:.3f}")
    print(f"Macro F1: {macro_f1:.3f}")

    return predictions


def main() -> None:
    train = load_dataset(DEFAULT_TRAIN_PATH)
    test = load_dataset(DEFAULT_TEST_PATH)

    print(f"Train: {len(train)}")
    print(f"Test: {len(test)}")

    evaluate_model("Модель A: только слова", WordExtractor(), train, test)
    evaluate_model("Модель B: слова + биграммы", WordNgramExtractor(1, 2), train, test)


if __name__ == "__main__":
    main()

