"""Сериализация и загрузка обученных моделей."""

import pickle
from pathlib import Path
from typing import Any, TypeVar

from .exceptions import ModelStorageError

T = TypeVar("T")


class ModelStorage:
    """Сохранение и загрузка обученных моделей и пайплайнов."""

    @staticmethod
    def save(model: Any, path: str | Path) -> None:
        target = Path(path)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("wb") as file:
                pickle.dump(model, file)
        except OSError as exc:
            raise ModelStorageError(f"Не удалось сохранить модель в {target}: {exc}") from exc

    @staticmethod
    def load(path: str | Path, expected_type: type[T] | None = None) -> Any:
        target = Path(path)
        if not target.exists():
            raise ModelStorageError(f"Файл модели не найден: {target}")
        try:
            with target.open("rb") as file:
                model = pickle.load(file)
        except (OSError, pickle.UnpicklingError, EOFError) as exc:
            raise ModelStorageError(f"Не удалось загрузить модель из {target}: {exc}") from exc

        if expected_type is not None and not isinstance(model, expected_type):
            raise ModelStorageError(
                f"Ожидался объект {expected_type.__name__}, но загружен {type(model).__name__}"
            )
        return model
