"""Извлечение признаков из текста (паттерн Strategy + Template Method)."""

import functools
import re
import unicodedata
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import override

from .dataset import Language
from .exceptions import EmptyTextError

# Разные апострофы узбекской латиницы (o‘, g’, oʻ ...) приводим к одному.
_APOSTROPHES = str.maketrans({"‘": "'", "’": "'", "ʻ": "'", "ʼ": "'", "`": "'", "´": "'"})
# Слово: буквы любого алфавита, внутри допускаются апострофы (bo'lmayapti).
_WORD_RE = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*")

NEGATIONS: frozenset[str] = frozenset({
    "не", "нет",
    "жоқ", "емес",
    "yo'q", "emas", "yoq",
})

LANGUAGE_STOPWORDS: dict[Language, str] = {
    Language.RU: "russian",
    Language.KK_CYRL: "kazakh",
    Language.KK_LATN: "kazakh",
    Language.UZ_CYRL: "uzbek",
    Language.UZ_LATN: "uzbek",
}

EXTRA_STOPWORDS: dict[Language, frozenset[str]] = {
    Language.RU: frozenset({
        "я", "мне", "меня", "мой", "моя", "мое", "мои",
        "вы", "вас", "ваш", "ваша",
        "мы", "нам", "наш",
        "он", "она", "они", "это",
        "как", "что", "где", "когда",
        "ли", "же", "бы",
        "и", "а", "но", "или",
        "в", "на", "по", "для", "с", "со",
        "у", "к", "из", "от", "до",
    }),
    Language.KK_CYRL: frozenset({
        "мен", "сен", "ол", "біз", "сіз", "олар",
        "маған", "саған", "бізге", "сізге",
        "менің", "сенің", "біздің",
    }),
    Language.KK_LATN: frozenset({
        "men", "sen", "u", "ol", "biz", "siz", "ular", "olar",
        "menga", "senga", "bizga", "sizga", "magan", "sagan",
        "mening", "sening", "bizning",
    }),
    Language.UZ_CYRL: frozenset({
        "мен", "сен", "у", "биз", "сиз", "улар",
        "менга", "сенга", "бизга", "сизга",
        "менинг", "сизнинг",
    }),
    Language.UZ_LATN: frozenset({
        "men", "sen", "u", "biz", "siz", "ular",
        "menga", "senga", "bizga", "sizga",
        "mening", "sizning",
    }),
}


@functools.lru_cache(maxsize=16)
def get_stopwords(
    language: Language,
    preserve_negations: bool = True,
) -> frozenset[str]:
    """Возвращает стоп-слова для языка с безопасным fallback без падения на NLTK."""
    words: set[str] = set()
    nltk_lang = LANGUAGE_STOPWORDS.get(language)
    if nltk_lang:
        try:
            from nltk.corpus import stopwords

            words.update(normalize(w) for w in stopwords.words(nltk_lang))
        except (ImportError, LookupError, OSError):
            pass

    words.update(EXTRA_STOPWORDS.get(language, frozenset()))
    if preserve_negations:
        words -= NEGATIONS
    return frozenset(words)


def normalize(text: str) -> str:
    """Юникод-нормализация, нижний регистр, единые апострофы."""
    return unicodedata.normalize("NFC", text).lower().translate(_APOSTROPHES)


def normalize_key(text: str) -> str:
    """Нормализация текста в канонический ключ для сравнения и дедупликации."""
    return " ".join(_WORD_RE.findall(normalize(text)))


def _build_word_ngrams(
    words: Sequence[str],
    n_min: int,
    n_max: int,
    bigram_prefix: str = "bigram",
) -> list[str]:
    features: list[str] = []
    for n in range(n_min, n_max + 1):
        for i in range(len(words) - n + 1):
            ngram = " ".join(words[i : i + n])
            if n == 1:
                features.append(f"word:{ngram}")
            elif n == 2:
                features.append(f"{bigram_prefix}:{ngram}")
            else:
                features.append(f"{n}gram:{ngram}")
    return features


class FeatureExtractor(ABC):
    """Превращает текст в список признаков (Template Method)."""

    def __call__(self, text: str) -> list[str]:
        if not text or not text.strip():
            raise EmptyTextError("Пустой текст")
        return self.extract(normalize(text))

    @abstractmethod
    def extract(self, normalized: str) -> list[str]:
        """Признаки из уже нормализованного текста."""


class WordExtractor(FeatureExtractor):
    """Признаки — слова."""

    @override
    def extract(self, normalized: str) -> list[str]:
        return _WORD_RE.findall(normalized)


class WordNgramExtractor(FeatureExtractor):
    """Извлекает слова и последовательности соседних слов."""

    def __init__(self, n_min: int = 1, n_max: int = 2) -> None:
        if not 1 <= n_min <= n_max:
            raise ValueError("нужно 1 <= n_min <= n_max")
        self.n_min = n_min
        self.n_max = n_max

    @override
    def extract(self, normalized: str) -> list[str]:
        words = _WORD_RE.findall(normalized)
        return _build_word_ngrams(words, self.n_min, self.n_max, bigram_prefix="bigram")


class CharNgramExtractor(FeatureExtractor):
    """Признаки — символьные n-граммы внутри слов (для определения языка)."""

    def __init__(self, n_min: int = 1, n_max: int = 3) -> None:
        if not 1 <= n_min <= n_max:
            raise ValueError("нужно 1 <= n_min <= n_max")
        self.n_min = n_min
        self.n_max = n_max

    @override
    def extract(self, normalized: str) -> list[str]:
        features: list[str] = []
        for word in _WORD_RE.findall(normalized):
            padded = f" {word} "
            for n in range(self.n_min, self.n_max + 1):
                features.extend(padded[i : i + n] for i in range(len(padded) - n + 1))
        return features


class LanguageAwareNgramExtractor:
    """Извлекает n-граммы с учётом языка и его стоп-слов."""

    def __init__(
        self,
        n_min: int = 1,
        n_max: int = 2,
        preserve_negations: bool = True,
    ) -> None:
        if not 1 <= n_min <= n_max:
            raise ValueError("нужно 1 <= n_min <= n_max")
        self.n_min = n_min
        self.n_max = n_max
        self.preserve_negations = preserve_negations

    def __call__(self, text: str, language: Language) -> list[str]:
        if not text or not text.strip():
            raise EmptyTextError("Пустой текст")
        normalized = normalize(text)
        stop_words = get_stopwords(language, preserve_negations=self.preserve_negations)
        words = [w for w in _WORD_RE.findall(normalized) if w not in stop_words]
        return _build_word_ngrams(words, self.n_min, self.n_max, bigram_prefix="bigram")
