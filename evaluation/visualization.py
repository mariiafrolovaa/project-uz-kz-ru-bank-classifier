"""Визуализация матрицы ошибок."""

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_confusion_matrix(
    matrix: Sequence[Sequence[int | float]],
    labels: Sequence[str],
    title: str = "Матрица ошибок",
    save_to: str | Path | None = None,
    normalize: bool = True,
) -> None:
    """Рисует матрицу ошибок. normalize=True показывает доли по строкам."""
    if not labels:
        raise ValueError("Список labels не может быть пустым")

    counts = np.asarray(matrix, dtype=float)
    if counts.shape != (len(labels), len(labels)):
        raise ValueError(f"Ожидалась матрица {len(labels)}x{len(labels)}, получена {counts.shape}")

    data = counts
    if normalize:
        row_sums = counts.sum(axis=1, keepdims=True)
        data = np.divide(counts, row_sums, out=np.zeros_like(counts), where=row_sums > 0)

    size = max(6, 0.5 * len(labels))
    fig, ax = plt.subplots(figsize=(size + 2, size))
    image = ax.imshow(data, cmap="Blues", vmin=0, vmax=1 if normalize else None)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Предсказанная тема")
    ax.set_ylabel("Настоящая тема")
    ax.set_title(title)
    fig.colorbar(image, ax=ax)

    threshold = data.max() / 2 if data.max() > 0 else 0
    for i in range(len(labels)):
        for j in range(len(labels)):
            if counts[i, j] > 0:
                ax.text(
                    j,
                    i,
                    str(int(counts[i, j])),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if data[i, j] > threshold else "black",
                )

    fig.tight_layout()
    if save_to is not None:
        target = Path(save_to)
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
    else:
        plt.show()
    plt.close(fig)
