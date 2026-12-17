"""Confusion matrix figures."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay  # noqa: E402


def save_confusion_matrix(metrics: dict, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    display = ConfusionMatrixDisplay(np.array(metrics["confusion_matrix"]),
                                     display_labels=metrics["labels"])
    display.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
    ax.set_title(f"{title}\nmacro-F1 {metrics['macro_f1']:.3f}, accuracy {metrics['accuracy']:.3f}")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
