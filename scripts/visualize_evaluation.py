"""Матрицы ошибок тематической модели на test_fixed.csv."""

from core.config import DEFAULT_TEST_PATH, DEFAULT_TRAIN_PATH, REPORTS_DIR
from core.dataset import load_dataset
from core.topic import TopicClassifier
from evaluation.confusion_matrix import confusion_matrix
from evaluation.visualization import plot_confusion_matrix


def main() -> None:
    train = load_dataset(DEFAULT_TRAIN_PATH)
    test = load_dataset(DEFAULT_TEST_PATH)

    classifier = TopicClassifier().fit_dataset(train)
    y_true = test.paths
    y_pred = [p.label for p in classifier.classify_many(test.texts)]

    top_true = [path.split("/")[0] for path in y_true]
    top_pred = [path.split("/")[0] for path in y_pred]
    top_labels = sorted(set(top_true) | set(top_pred))
    plot_confusion_matrix(
        confusion_matrix(top_true, top_pred, top_labels),
        top_labels,
        title="Темы верхнего уровня (доли по строкам)",
        save_to=REPORTS_DIR / "confusion_top.png",
    )

    labels = sorted(set(y_true) | set(y_pred))
    plot_confusion_matrix(
        confusion_matrix(y_true, y_pred, labels),
        labels,
        title="Темы по листьям (доли по строкам)",
        save_to=REPORTS_DIR / "confusion_leaves.png",
    )

    print(f"Сохранено в {REPORTS_DIR}")


if __name__ == "__main__":
    main()

