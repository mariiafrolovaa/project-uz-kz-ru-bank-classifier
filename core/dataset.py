"""Данные: язык, пример обращения, набор данных и работа с CSV."""

import csv
import io
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Self

from .exceptions import DataFormatError, EmptyDatasetError, TaxonomyError
from .taxonomy import DEFAULT_TAXONOMY, Taxonomy

REQUIRED_COLUMNS = ("text", "lang", "topic_path")


class Language(StrEnum):
    RU = "ru"
    UZ_CYRL = "uz-cyrl"
    UZ_LATN = "uz-latn"
    KK_CYRL = "kk-cyrl"
    KK_LATN = "kk-latn"


@dataclass(frozen=True, slots=True)
class Example:
    """Одна размеченная фраза."""

    text: str
    lang: Language
    path: str

    @property
    def topic(self) -> str:
        """Тема верхнего уровня."""
        return self.path.split("/", 1)[0]

    @property
    def depth(self) -> int:
        return self.path.count("/") + 1


class Dataset:
    """Набор примеров с операторами контейнера."""

    def __init__(self, examples: Iterable[Example] = (), duplicates_removed: int = 0) -> None:
        self._examples: list[Example] = list(examples)
        self.duplicates_removed = duplicates_removed

    def __len__(self) -> int:
        return len(self._examples)

    def __iter__(self) -> Iterator[Example]:
        return iter(self._examples)

    def __getitem__(self, index: int | slice) -> Example | Self:
        match index:
            case int():
                return self._examples[index]
            case slice():
                return type(self)(self._examples[index])
            case _:
                raise TypeError(f"индекс должен быть int или slice, а не {type(index).__name__}")

    def __add__(self, other: object) -> Self:
        if not isinstance(other, Dataset):
            return NotImplemented
        return type(self)([*self._examples, *other._examples])

    def __repr__(self) -> str:
        return f"Dataset({len(self)} примеров)"

    @property
    def texts(self) -> list[str]:
        return [ex.text for ex in self]

    @property
    def languages(self) -> list[str]:
        return [str(ex.lang) for ex in self]

    @property
    def paths(self) -> list[str]:
        return [ex.path for ex in self]

    @property
    def topics(self) -> list[str]:
        return [ex.topic for ex in self]

    def counts(self, key: Callable[[Example], str]) -> Counter[str]:
        return Counter(key(ex) for ex in self)

    def filter(self, predicate: Callable[[Example], bool]) -> Self:
        return type(self)(ex for ex in self if predicate(ex))

    def deduplicate(self) -> Self:
        """Убирает повторы. Один и тот же текст с разной разметкой — ошибка."""
        seen: dict[str, Example] = {}
        for ex in self:
            key = " ".join(ex.text.casefold().split())
            if (first := seen.get(key)) is None:
                seen[key] = ex
            elif (first.lang, first.path) != (ex.lang, ex.path):
                raise DataFormatError(
                    f"один текст размечен по-разному: {ex.text!r} "
                    f"({first.lang}, {first.path}) и ({ex.lang}, {ex.path})"
                )
        removed = len(self) - len(seen)
        return type(self)(seen.values(), duplicates_removed=removed)

    def split(self, test_ratio: float = 0.2, seed: int = 42) -> tuple[Self, Self]:
        """Стратифицированное деление: каждая пара (язык, путь) делится в одной пропорции.

        Если в группе всего 1 пример, он целиком остаётся в обучающей части.
        """
        if not 0 < test_ratio < 1:
            raise ValueError("test_ratio должен быть между 0 и 1")
        rng = random.Random(seed)
        groups: dict[tuple[str, str], list[Example]] = defaultdict(list)
        for ex in self:
            groups[(str(ex.lang), ex.path)].append(ex)
        train: list[Example] = []
        test: list[Example] = []
        for key in sorted(groups):
            items = groups[key][:]
            rng.shuffle(items)
            n_test = max(1, round(len(items) * test_ratio)) if len(items) > 1 else 0
            test.extend(items[:n_test])
            train.extend(items[n_test:])
        return type(self)(train), type(self)(test)

    def save(self, path: str | Path) -> None:
        """Сохраняет датасет в CSV в кодировке UTF-8 с BOM."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(REQUIRED_COLUMNS)
            for example in self:
                writer.writerow([example.text, str(example.lang), example.path])


def _detect_delimiter(header_line: str) -> str:
    """Google Таблицы дают «,», русский Excel — «;»."""
    return ";" if header_line.count(";") > header_line.count(",") else ","


def load_dataset(path: str | Path, taxonomy: Taxonomy = DEFAULT_TAXONOMY) -> Dataset:
    """Читает CSV (text, lang, topic_path), проверяет разметку и убирает дубли."""
    target = Path(path)
    try:
        raw = target.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DataFormatError(f"{target.name}: файл должен быть в кодировке UTF-8") from exc
    if not raw.strip():
        raise EmptyDatasetError(f"{target.name}: файл пустой")

    reader = csv.reader(io.StringIO(raw), delimiter=_detect_delimiter(raw.splitlines()[0]))
    header = [cell.strip() for cell in next(reader)]
    if tuple(header[:3]) != REQUIRED_COLUMNS:
        raise DataFormatError(
            f"{target.name}: первые колонки должны называться {', '.join(REQUIRED_COLUMNS)}, "
            f"а найдено: {', '.join(header[:3])}"
        )

    examples: list[Example] = []
    errors: list[str] = []
    for line_no, row in enumerate(reader, start=2):
        if not any(cell.strip() for cell in row):
            continue
        if len(row) < 3:
            errors.append(f"строка {line_no}: ожидалось 3 колонки, найдено {len(row)}")
            continue
        text, lang, topic = (cell.strip() for cell in row[:3])
        if not text:
            errors.append(f"строка {line_no}: пустой текст")
            continue
        try:
            language = Language(lang)
        except ValueError:
            errors.append(f"строка {line_no}: неизвестный язык {lang!r}")
            continue
        try:
            taxonomy.validate(topic)
        except TaxonomyError as exc:
            errors.append(f"строка {line_no}: {exc}")
            continue
        examples.append(Example(text, language, topic))

    if errors:
        shown = "\n  ".join(errors[:10])
        more = f"\n  ... и ещё {n - 10}" if (n := len(errors)) > 10 else ""
        raise DataFormatError(f"{target.name}: ошибок в разметке — {n}\n  {shown}{more}")
    if not examples:
        raise EmptyDatasetError(f"{target.name}: нет ни одного примера")
    return Dataset(examples).deduplicate()
