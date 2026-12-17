"""Leakage-safe cross-validation on the training rows."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from .config import CV_FOLDS, SEED, TARGET, TEXT_COLS
from .pipeline import build_pipeline
from .spec import ModelConfig

Folds = list[tuple[np.ndarray, np.ndarray]]


def duplicate_groups(df: pd.DataFrame) -> np.ndarray:
    """Tickets with the same description (ignoring case and spacing) share a group id.

    The subject is used only when there is no description, so a copy whose
    subject went missing is still caught. Tickets with no text at all each
    get their own group.
    """
    text = df[TEXT_COLS].astype(object).fillna("").astype(str)
    text = text.apply(lambda col: col.str.lower().str.split().str.join(" "))
    subject, description = text["subject"], text["description"]
    key = ("d:" + description).where(description != "", "s:" + subject)
    ids = pd.factorize(key)[0]
    empty = (key == "s:").to_numpy()
    ids[empty] = np.arange(empty.sum()) + ids.max() + 1
    return ids


def cv_folds(df: pd.DataFrame, n_splits: int = CV_FOLDS) -> Folds:
    groups = duplicate_groups(df)
    per_class = pd.Series(groups).groupby(df[TARGET].to_numpy()).nunique()
    short = per_class[per_class < n_splits]
    if not short.empty:
        raise ValueError(f"need at least {n_splits} distinct tickets per class for "
                         f"{n_splits}-fold CV; too few in: {short.to_dict()}")
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    return list(splitter.split(df, df[TARGET], groups))


def out_of_fold_proba(config: ModelConfig, df: pd.DataFrame,
                      folds: Folds) -> tuple[np.ndarray, list[str]]:
    """Probabilities for each row from a model that never saw it.

    Columns follow the sorted label list of the whole frame. A class absent
    from a fold's fitting rows gets probability 0 rather than shifting columns.
    Rows that no fold holds out stay NaN.
    """
    labels = sorted(df[TARGET].unique())
    column = {label: i for i, label in enumerate(labels)}
    proba = np.full((len(df), len(labels)), np.nan)
    for fit_idx, held_idx in folds:
        fit = df.iloc[fit_idx]
        pipe = build_pipeline(config).fit(fit, fit[TARGET])
        block = np.zeros((len(held_idx), len(labels)))
        block[:, [column[c] for c in pipe.classes_]] = pipe.predict_proba(df.iloc[held_idx])
        proba[held_idx] = block
    return proba, labels


def fold_macro_f1(y_true, proba: np.ndarray, folds: Folds, labels: list[str]) -> list[float]:
    """Macro-F1 of each fold's held-out rows, scored over the full label set."""
    y_true = np.asarray(y_true)
    predicted = np.asarray(labels)[proba.argmax(axis=1)]
    return [round(float(f1_score(y_true[held], predicted[held], labels=labels,
                                 average="macro", zero_division=0)), 4)
            for _, held in folds]
