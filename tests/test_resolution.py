import pytest

from core.classifier import Prediction
from core.resolution import (
    common_prefix,
    resolve_language,
    resolve_topic,
)


def test_common_prefix():
    assert common_prefix(["переводы/входящие/на_карту", "переводы/исходящие/на_карту"]) == "переводы"
    assert common_prefix(["переводы/входящие/на_карту", "переводы/входящие/золотая_корона"]) == "переводы/входящие"
    assert common_prefix(["баланс", "услуги/отключить"]) == ""
    assert common_prefix([]) == ""


def test_resolve_topic_outcomes():
    # 1. Нет знакомых слов -> unknown
    unknown_pred = Prediction("баланс", {"баланс": -1.0, "услуги": -2.0}, known=0, total=3)
    res_unknown = resolve_topic(unknown_pred, threshold=0.6)
    assert res_unknown.unknown is True
    assert res_unknown.partial is False
    assert not res_unknown.matches("баланс")

    # 2. Уверенность выше порога -> полный путь
    confident_pred = Prediction("услуги/отключить", {"услуги/отключить": 0.0, "баланс": -5.0}, known=3, total=3)
    res_full = resolve_topic(confident_pred, threshold=0.6)
    assert res_full.unknown is False
    assert res_full.partial is False
    assert res_full.path == "услуги/отключить"
    assert res_full.matches("услуги/отключить")
    assert not res_full.matches("услуги/подключить")

    # 3. Уверенность ниже порога -> общий префикс + partial=True
    uncertain_pred = Prediction(
        "переводы/входящие/на_карту",
        {
            "переводы/входящие/на_карту": -1.0,
            "переводы/исходящие/на_карту": -1.1,
            "переводы/входящие/золотая_корона": -1.2,
        },
        known=2,
        total=3,
    )
    res_partial = resolve_topic(uncertain_pred, threshold=0.6, top_k=3)
    assert res_partial.partial is True
    assert res_partial.path == "переводы"
    assert res_partial.matches("переводы/входящие/на_карту")
    assert not res_partial.matches("баланс")

    # 4. Уверенность ниже порога и нет общего начала -> partial=False, path=""
    disjoint_pred = Prediction(
        "баланс",
        {"баланс": -1.0, "услуги/отключить": -1.1, "отделение/жалоба": -1.2},
        known=1,
        total=2,
    )
    res_none = resolve_topic(disjoint_pred, threshold=0.6, top_k=3)
    assert res_none.path == ""
    assert res_none.partial is False


def test_resolve_topic_validation_and_language():
    pred = Prediction("ru", {"ru": 0.0, "uz-latn": -3.0}, known=5, total=5)
    lang_ok = resolve_language(pred, min_confidence=0.5)
    assert not lang_ok.unknown
    assert lang_ok.label == "ru"

    empty_pred = Prediction("ru", {"ru": -1.0}, known=0, total=0)
    assert resolve_language(empty_pred).unknown is True

    with pytest.raises(ValueError):
        resolve_topic(pred, threshold=1.5)
