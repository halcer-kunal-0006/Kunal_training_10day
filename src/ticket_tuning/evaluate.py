"""Metrics and error tables, computed from predictions only."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)

from .config import ID_COL, TARGET, TEXT_COLS


def _roc_auc(y_true, proba: np.ndarray, labels: list[str]) -> float | None:
    """Macro one-vs-rest AUC, or None when a class is absent (AUC is undefined)."""
    if set(y_true) != set(labels) or len(labels) < 2:
        return None
    if len(labels) == 2:
        value = roc_auc_score(np.asarray(y_true) == labels[1], proba[:, 1])
    else:
        value = roc_auc_score(y_true, proba, labels=labels, multi_class="ovr", average="macro")
    return round(float(value), 4)


def compute_metrics(y_true, y_pred, proba: np.ndarray, labels: list[str]) -> dict:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    hits = matrix.diagonal()
    per_class = {
        label: {
            "precision": round(float(precision[i]), 4),
            "recall": round(float(recall[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(support[i]),
            "false_positives": int(matrix[:, i].sum() - hits[i]),
            "false_negatives": int(matrix[i].sum() - hits[i]),
        }
        for i, label in enumerate(labels)
    }
    return {
        "macro_f1": round(float(f1.mean()), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "roc_auc_ovr_macro": _roc_auc(y_true, proba, labels),
        "labels": labels,
        "confusion_matrix": matrix.tolist(),
        "per_class": per_class,
    }


def misclassified(df: pd.DataFrame, proba: np.ndarray, labels: list[str]) -> pd.DataFrame:
    """Wrongly predicted tickets, most confident mistakes first."""
    table = df[[ID_COL, *TEXT_COLS, TARGET]].rename(columns={TARGET: "actual"}).assign(
        predicted=np.asarray(labels)[proba.argmax(axis=1)],
        confidence=proba.max(axis=1).round(4),
    )
    wrong = table[table["actual"] != table["predicted"]]
    return wrong.sort_values(["confidence", ID_COL], ascending=[False, True]).reset_index(drop=True)
