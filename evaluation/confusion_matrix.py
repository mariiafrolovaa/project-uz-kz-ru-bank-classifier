"""Расчёт матрицы ошибок классификации."""

from collections.abc import Sequence


def confusion_matrix(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] | None = None,
) -> list[list[int]]:
    """Строит матрицу ошибок классификации."""
    if len(y_true) != len(y_pred):
        raise ValueError("Размеры выборок должны совпадать")
    if not y_true:
        raise ValueError("Выборка не может быть пустой")

    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))

    label_to_index = {label: index for index, label in enumerate(labels)}
    if len(label_to_index) != len(labels):
        raise ValueError("Список labels содержит дубликаты")

    matrix = [[0 for _ in labels] for _ in labels]
    for true, pred in zip(y_true, y_pred):
        if true not in label_to_index:
            raise ValueError(f"Обнаружена метка {true!r}, отсутствующая в labels")
        if pred not in label_to_index:
            raise ValueError(f"Обнаружена метка {pred!r}, отсутствующая в labels")
        matrix[label_to_index[true]][label_to_index[pred]] += 1

    return matrix
