import pytest

from core.dataset import Language
from core.exceptions import EmptyTextError
from core.features import LanguageAwareNgramExtractor, WordNgramExtractor


def test_word_ngram_extractor():
    features = WordNgramExtractor(1, 2)("Я хочу отключить платную услугу")

    assert features == [
        "word:я", "word:хочу", "word:отключить", "word:платную", "word:услугу",
        "bigram:я хочу", "bigram:хочу отключить",
        "bigram:отключить платную", "bigram:платную услугу",
    ]


def test_language_aware_extractor_preserves_negations():
    extractor = LanguageAwareNgramExtractor(n_min=1, n_max=2, preserve_negations=True)
    features = extractor("Я не могу войти в приложение", Language.RU)

    assert "word:я" not in features
    assert "word:в" not in features
    assert "word:не" in features
    assert "bigram:не могу" in features


def test_extractor_empty_text_raises():
    with pytest.raises(EmptyTextError):
        WordNgramExtractor()("   ")
