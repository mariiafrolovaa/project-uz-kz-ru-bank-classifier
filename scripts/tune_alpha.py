"""Подбор параметра сглаживания alpha для тематической модели."""

from core.config import DEFAULT_TEST_PATH, DEFAULT_TRAIN_PATH
from core.dataset import Dataset, load_dataset
from core.topic import TopicClassifier
from evaluation.metrics import accuracy_score, macro_f1_score

ALPHAS = [0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0]
SEED = 42


def evaluate(alpha: float, train: Dataset, test: Dataset) -> tuple[float, float]:
    classifier = TopicClassifier(alpha=alpha).fit_dataset(train)
    predicted = [p.label for p in classifier.classify_many(test.texts)]
    return accuracy_score(test.paths, predicted), macro_f1_score(test.paths, predicted)


def main() -> None:
    train_full = load_dataset(DEFAULT_TRAIN_PATH)
    test = load_dataset(DEFAULT_TEST_PATH)
    train, val = train_full.split(test_ratio=0.2, seed=SEED)

    print(f"train={len(train)}  val={len(val)}  test={len(test)}\n")
    print("Подбор alpha на валидации:")

    scores: dict[float, float] = {}
    for alpha in ALPHAS:
        accuracy, macro_f1 = evaluate(alpha, train, val)
        scores[alpha] = macro_f1
        print(f"  alpha={alpha:<4}  accuracy={accuracy:.3f}  macro F1={macro_f1:.3f}")

    best_alpha = max(scores, key=scores.__getitem__)
    print(f"\nЛучшая alpha (по macro F1 на валидации): {best_alpha}")

    accuracy, macro_f1 = evaluate(best_alpha, train_full, test)
    print("\nИтог на тестовой выборке (test_fixed.csv):")
    print(f"  alpha={best_alpha}  accuracy={accuracy:.3f}  macro F1={macro_f1:.3f}")


if __name__ == "__main__":
    main()

