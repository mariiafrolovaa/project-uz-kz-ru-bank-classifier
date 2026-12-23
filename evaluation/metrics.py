"""Метрики качества классификации."""

from collections import Counter
from collections.abc import Sequence


def accuracy_score(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    if len(y_true) != len(y_pred):
        raise ValueError("Размеры выборок должны совпадать")
    if not y_true:
        raise ValueError("Выборка не может быть пустой")

    correct = sum(true == pred for true, pred in zip(y_true, y_pred))
    return correct / len(y_true)


def precision_recall_f1(
    y_true: Sequence[str],
    y_pred: Sequence[str],
) -> dict[str, dict[str, float]]:
    if len(y_true) != len(y_pred):
        raise ValueError("Размеры выборок должны совпадать")
    if not y_true:
        raise ValueError("Выборка не может быть пустой")

    true_counts = Counter(y_true)
    pred_counts = Counter(y_pred)
    tp_counts = Counter(
        true for true, pred in zip(y_true, y_pred) if true == pred
    )

    classes = sorted(set(true_counts) | set(pred_counts))
    results: dict[str, dict[str, float]] = {}

    for label in classes:
        tp = tp_counts[label]
        fp = pred_counts[label] - tp
        fn = true_counts[label] - tp

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )

        results[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    return results


def macro_f1_score(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    scores = precision_recall_f1(y_true, y_pred)
    return sum(m["f1"] for m in scores.values()) / len(scores)
