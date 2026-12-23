"""Собственные исключения проекта."""

__all__ = [
    "ClassifierError",
    "DataFormatError",
    "EmptyDatasetError",
    "EmptyTextError",
    "ModelStorageError",
    "NotFittedError",
    "TaxonomyError",
]


class ClassifierError(Exception):
    """Базовое исключение проекта."""


class NotFittedError(ClassifierError):
    """Модель используется до обучения."""


class EmptyTextError(ClassifierError):
    """Текст пустой."""


class EmptyDatasetError(ClassifierError):
    """В наборе данных нет ни одного примера."""


class DataFormatError(ClassifierError):
    """CSV-файл имеет неверный формат или содержит ошибки разметки."""


class TaxonomyError(ClassifierError):
    """Путь темы отсутствует в дереве тем."""


class ModelStorageError(ClassifierError):
    """Ошибка при сохранении или загрузке модели."""
