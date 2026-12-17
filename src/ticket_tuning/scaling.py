"""Decision-threshold shift for one class: multiply its probability, then argmax.

Factors are tuned on out-of-fold predictions from the training rows only, so
neither validation nor test rows influence them.
"""
import numpy as np
from sklearn.metrics import f1_score

from .cv import Folds, fold_macro_f1

SCALE_GRID = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)


def _column(labels: list[str], target: str) -> int:
    if target not in labels:
        raise ValueError(f"class '{target}' is not among the labels {labels}")
    return labels.index(target)


def scale_proba(proba: np.ndarray, labels: list[str], target: str, factor: float) -> np.ndarray:
    """Probabilities with the target class multiplied by factor, rows renormalized."""
    if not factor > 0:
        raise ValueError("factor must be positive")
    scaled = np.array(proba, dtype=float)
    scaled[:, _column(labels, target)] *= factor
    return scaled / scaled.sum(axis=1, keepdims=True)


def tune_scale(y_true, proba: np.ndarray, labels: list[str], target: str,
               grid: tuple[float, ...] = SCALE_GRID) -> float:
    """Factor with the best macro-F1. Ties go to the factor nearest 1 (smallest change)."""
    if np.isnan(proba).any():
        raise ValueError("probabilities contain NaN")
    y_true = np.asarray(y_true)

    def score(factor: float) -> float:
        predicted = np.asarray(labels)[scale_proba(proba, labels, target, factor).argmax(axis=1)]
        return f1_score(y_true, predicted, labels=labels, average="macro", zero_division=0)

    return max(grid, key=lambda f: (round(score(f), 10), -abs(np.log(f))))


def nested_scale_scores(y_true, proba: np.ndarray, folds: Folds, labels: list[str],
                        target: str) -> tuple[list[float], list[float]]:
    """Per-fold macro-F1 where each fold is scaled by a factor tuned on the other folds.

    Tuning and scoring on the same rows would flatter the result, so each
    fold only ever sees a factor learned from the remaining folds.
    """
    y_true = np.asarray(y_true)
    held_sets = [held for _, held in folds]
    scored, factors = [], []
    for i, held in enumerate(held_sets):
        rest = np.concatenate([h for j, h in enumerate(held_sets) if j != i])
        factor = tune_scale(y_true[rest], proba[rest], labels, target)
        scaled = scale_proba(proba[held], labels, target, factor)
        scored.append(fold_macro_f1(y_true[held], scaled, [(None, np.arange(len(held)))], labels)[0])
        factors.append(factor)
    return scored, factors
