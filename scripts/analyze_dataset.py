"""Распределение примеров по языкам и темам."""

from collections import Counter

from core.config import DEFAULT_DATASET_PATH
from core.dataset import load_dataset


def main() -> None:
    dataset = load_dataset(DEFAULT_DATASET_PATH)

    counts = Counter(zip(dataset.languages, dataset.paths))
    languages = sorted(set(dataset.languages))
    topics = sorted(set(dataset.paths))

    print(f"Всего примеров: {len(dataset)} (дублей удалено: {dataset.duplicates_removed})\n")

    print(f"{'тема':36}" + "".join(f"{lang:>9}" for lang in languages) + f"{'всего':>9}")
    for topic in topics:
        row = [counts[(lang, topic)] for lang in languages]
        print(f"{topic:36}" + "".join(f"{n:>9}" for n in row) + f"{sum(row):>9}")

    totals = [sum(counts[(lang, t)] for t in topics) for lang in languages]
    print(f"{'ИТОГО':36}" + "".join(f"{n:>9}" for n in totals) + f"{sum(totals):>9}")


if __name__ == "__main__":
    main()

