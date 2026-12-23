"""Разбор ошибок тематической модели на тестовой выборке."""

import sys
from collections import defaultdict

from core.config import DEFAULT_TEST_PATH, DEFAULT_TRAIN_PATH
from core.dataset import load_dataset
from core.topic import TopicClassifier

TOP_PAIRS = 15
EXAMPLES_PER_PAIR = 3

type Errors = dict[tuple[str, str], list[str]]


def collect_errors() -> tuple[Errors, int]:
    train = load_dataset(DEFAULT_TRAIN_PATH)
    test = load_dataset(DEFAULT_TEST_PATH)

    classifier = TopicClassifier(alpha=1.0).fit_dataset(train)
    predictions = classifier.classify_many(test.texts)

    errors: Errors = defaultdict(list)
    for text, true_label, prediction in zip(test.texts, test.paths, predictions):
        if prediction.label != true_label:
            errors[(true_label, prediction.label)].append(text)
    return errors, len(test)


def print_summary(errors: Errors, total: int) -> None:
    n_errors = sum(len(v) for v in errors.values())
    same_topic = sum(
        len(v)
        for (true_label, predicted), v in errors.items()
        if true_label.split("/")[0] == predicted.split("/")[0]
    )
    print(f"Ошибок: {n_errors} из {total} ({n_errors / total:.1%})")
    print(f"Из них внутри одной темы верхнего уровня: {same_topic} ({same_topic / n_errors:.1%})")


def print_top_pairs(errors: Errors) -> None:
    print(f"\nТОП-{TOP_PAIRS} ПУТАНИЦ:")
    print("=" * 90)
    ranked = sorted(errors.items(), key=lambda item: len(item[1]), reverse=True)
    for (true_label, predicted), texts in ranked[:TOP_PAIRS]:
        print(f"\n{true_label} -> {predicted}: {len(texts)}")
        for text in texts[:EXAMPLES_PER_PAIR]:
            print(f"  - {text}")


def print_pair(errors: Errors, first: str, second: str) -> None:
    for true_label, predicted in ((first, second), (second, first)):
        texts = errors.get((true_label, predicted), [])
        print(f"\n{true_label} -> {predicted}: {len(texts)}")
        for text in texts:
            print(f"  - {text}")


def main() -> None:
    errors, total = collect_errors()
    if not errors:
        print("Ошибок нет.")
        return

    print_summary(errors, total)
    if len(sys.argv) == 3:
        print_pair(errors, sys.argv[1], sys.argv[2])
    else:
        print_top_pairs(errors)


if __name__ == "__main__":
    main()

