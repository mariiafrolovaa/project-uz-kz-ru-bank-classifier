from evaluation.confusion_matrix import confusion_matrix


def test_confusion_matrix():
    y_true = ["баланс", "баланс", "переводы", "переводы"]
    y_pred = ["баланс", "переводы", "переводы", "баланс"]

    labels = sorted(set(y_true) | set(y_pred))

    matrix = confusion_matrix(y_true, y_pred, labels)

    assert matrix == [
        [1, 1],
        [1, 1],
    ]