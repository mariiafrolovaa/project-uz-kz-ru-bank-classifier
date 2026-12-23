import pytest

from core.dataset import Dataset, Example, Language, load_dataset
from core.exceptions import DataFormatError, EmptyDatasetError


def test_dataset_deduplicate_and_conflict():
    ds = Dataset([
        Example("Хочу узнать баланс", Language.RU, "баланс"),
        Example("  хочу   узнать   баланс ", Language.RU, "баланс"),
    ]).deduplicate()
    assert len(ds) == 1
    assert ds.duplicates_removed == 1

    conflicting = Dataset([
        Example("Узнать баланс", Language.RU, "баланс"),
        Example("узнать баланс", Language.RU, "карты/привязать"),
    ])
    with pytest.raises(DataFormatError):
        conflicting.deduplicate()


def test_dataset_save_and_load_semicolon(tmp_path):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text(
        "text;lang;topic_path\n"
        "Хочу узнать баланс;ru;баланс\n"
        "Hisobimni bilmoqchiman;uz-latn;баланс\n",
        encoding="utf-8-sig",
    )

    loaded = load_dataset(csv_path)
    assert len(loaded) == 2

    saved_path = tmp_path / "saved.csv"
    loaded.save(saved_path)
    reloaded = load_dataset(saved_path)
    assert reloaded.texts == loaded.texts
    assert reloaded.paths == loaded.paths


def test_load_dataset_errors(tmp_path):
    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(EmptyDatasetError):
        load_dataset(empty_file)

    bad_rows = tmp_path / "bad.csv"
    bad_rows.write_text(
        "text,lang,topic_path\n"
        "Текст,unknown-lang,баланс\n"
        "Текст 2,ru,несуществующая/тема\n",
        encoding="utf-8",
    )
    with pytest.raises(DataFormatError) as exc_info:
        load_dataset(bad_rows)
    assert "ошибок в разметке — 2" in str(exc_info.value)
