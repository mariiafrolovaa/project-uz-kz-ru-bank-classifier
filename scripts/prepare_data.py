"""Готовит обучающую выборку: все примеры из dataset.csv, которых нет в test_fixed.csv."""

from core.config import DEFAULT_DATASET_PATH, DEFAULT_TEST_PATH, DEFAULT_TRAIN_PATH
from core.dataset import load_dataset
from core.features import normalize_key


def main() -> None:
    full = load_dataset(DEFAULT_DATASET_PATH)
    test = load_dataset(DEFAULT_TEST_PATH)

    test_keys = {normalize_key(text) for text in test.texts}
    train = full.filter(lambda example: normalize_key(example.text) not in test_keys)
    train.save(DEFAULT_TRAIN_PATH)

    overlap = {normalize_key(text) for text in train.texts} & test_keys
    print(f"Train: {len(train)}")
    print(f"Test: {len(test)}")
    print(f"Пересечение train и test: {len(overlap)}")


if __name__ == "__main__":
    main()

