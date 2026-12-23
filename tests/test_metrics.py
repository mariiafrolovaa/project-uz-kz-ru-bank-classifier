from evaluation.metrics import accuracy_score, precision_recall_f1


def test_accuracy_score():
    y_true = ["баланс", "баланс", "услуги", "приложение"]

    y_pred = ["баланс", "услуги", "услуги", "приложение"]

    assert accuracy_score(y_true, y_pred) == 0.75


def test_precision_recall_f1():
    y_true = ["баланс", "баланс", "услуги", "приложение"]

    y_pred = ["баланс", "услуги", "услуги", "приложение"]

    scores = precision_recall_f1(y_true, y_pred)

    assert scores["баланс"]["precision"] == 1.0
    assert scores["баланс"]["recall"] == 0.5
    assert scores["баланс"]["f1"] == 2 / 3

    assert scores["услуги"]["precision"] == 0.5
    assert scores["услуги"]["recall"] == 1.0
    assert scores["услуги"]["f1"] == 2 / 3

    assert scores["приложение"]["precision"] == 1.0
    assert scores["приложение"]["recall"] == 1.0
    assert scores["приложение"]["f1"] == 1.0