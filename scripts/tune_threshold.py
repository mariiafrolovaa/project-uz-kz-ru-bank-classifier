"""Подбор порога уверенности для маркера «подтема не уточнена»."""

from dataclasses import dataclass

from core.classifier import Prediction
from core.config import DEFAULT_ALPHA, DEFAULT_TEST_PATH, DEFAULT_TRAIN_PATH
from core.dataset import load_dataset
from core.resolution import resolve_topic
from core.topic import TopicClassifier

THRESHOLDS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
SEED = 42
PARTIAL_CREDIT = 0.5
WRONG_PENALTY = 1.0


@dataclass(frozen=True, slots=True)
class Report:
    threshold: float
    full: float
    full_acc: float
    partial: float
    partial_ok: float
    unanswered: float
    score: float


def evaluate(
    predictions: list[Prediction],
    gold_paths: list[str],
    threshold: float,
) -> Report:
    n = len(gold_paths)
    full_ok = full_bad = part_ok = part_bad = unanswered = 0

    for prediction, gold in zip(predictions, gold_paths):
        result = resolve_topic(prediction, threshold)
        if result.unknown or not result.path:
            unanswered += 1
        elif not result.partial:
            if result.matches(gold):
                full_ok += 1
            else:
                full_bad += 1
        elif result.matches(gold):
            part_ok += 1
        else:
            part_bad += 1

    full = full_ok + full_bad
    partial = part_ok + part_bad
    score = (
        full_ok + PARTIAL_CREDIT * part_ok - WRONG_PENALTY * (full_bad + part_bad)
    ) / n

    return Report(
        threshold=threshold,
        full=full / n,
        full_acc=full_ok / full if full else 0.0,
        partial=partial / n,
        partial_ok=part_ok / partial if partial else 0.0,
        unanswered=unanswered / n,
        score=score,
    )


def print_table(reports: list[Report]) -> None:
    print(
        f"{'порог':>6} {'полных':>8} {'точность':>9} {'частичных':>10} "
        f"{'верных':>7} {'без ответа':>11} {'оценка':>7}"
    )
    for r in reports:
        print(
            f"{r.threshold:>6.2f} {r.full:>8.1%} {r.full_acc:>9.1%} {r.partial:>10.1%} "
            f"{r.partial_ok:>7.1%} {r.unanswered:>11.1%} {r.score:>7.3f}"
        )


def main() -> None:
    train_full = load_dataset(DEFAULT_TRAIN_PATH)
    test = load_dataset(DEFAULT_TEST_PATH)
    train, val = train_full.split(test_ratio=0.2, seed=SEED)

    print(f"train={len(train)}  val={len(val)}  test={len(test)}\n")
    print("полных — доля полных ответов; точность — точность полных ответов;")
    print("частичных — доля ответов с маркером; верных — доля верных среди частичных;")
    print(f"оценка = полные верные + {PARTIAL_CREDIT} * частичные верные - {WRONG_PENALTY} * неверные\n")

    val_predictions = TopicClassifier(alpha=DEFAULT_ALPHA).fit_dataset(train).classify_many(val.texts)
    reports = [evaluate(val_predictions, val.paths, t) for t in THRESHOLDS]

    print("Подбор порога на валидации:")
    print_table(reports)

    best = max(reports, key=lambda r: r.score)
    print(f"\nЛучший порог по оценке: {best.threshold}")

    test_predictions = TopicClassifier(alpha=DEFAULT_ALPHA).fit_dataset(train_full).classify_many(test.texts)
    print("\nИтог на тестовой выборке (test_fixed.csv):")
    print_table([evaluate(test_predictions, test.paths, best.threshold)])


if __name__ == "__main__":
    main()

