"""Experiment definitions and the evaluator that turns a config into a record."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .config import TARGET
from .cv import Folds, fold_macro_f1, out_of_fold_proba
from .evaluate import compute_metrics
from .pipeline import build_pipeline
from .scaling import nested_scale_scores, scale_proba, tune_scale
from .spec import BASELINE, ModelConfig, changed_fields

# Each row changes ONE factor from the baseline, so any movement has one cause.
_FACTORS = {
    "min_df": [1, 3, 5],
    "ngram_range": [(1, 1), (1, 3)],
    "sublinear_tf": [False],
    "use_categorical": [False],
    "C": [0.1, 0.3, 3.0, 10.0, 30.0],
    "class_weight": ["balanced"],
}


def _label(value) -> str:
    if isinstance(value, tuple):
        return "-".join(map(str, value))
    return str(value).lower().replace(".", "p")


def rarest_class(df: pd.DataFrame) -> str:
    """Smallest class by row count (ties: alphabetical), the one a threshold shift targets."""
    counts = df[TARGET].value_counts()
    return min(counts.index, key=lambda label: (counts[label], label))


def single_factor_grid(scaled_class: str) -> list[tuple[str, ModelConfig]]:
    factors = {**_FACTORS, "tune_scale_for": [scaled_class]}
    return [(f"{field}={_label(value)}", BASELINE.replace(**{field: value}))
            for field, values in factors.items() for value in values]


def score(pipe, df: pd.DataFrame, config: ModelConfig, scale: float | None) -> dict:
    """Metrics of a fitted pipeline on df, with the class rescaling applied when configured."""
    labels = pipe.classes_.tolist()
    proba = pipe.predict_proba(df)
    if scale is not None:
        proba = scale_proba(proba, labels, config.tune_scale_for, scale)
    metrics = compute_metrics(df[TARGET].tolist(), np.asarray(labels)[proba.argmax(axis=1)].tolist(),
                              proba, labels)
    metrics["rows"] = len(df)
    return metrics


class Evaluator:
    """Scores configs on one fixed train/validation pair and one fixed set of CV folds."""

    def __init__(self, train: pd.DataFrame, val: pd.DataFrame, folds: Folds, inputs: dict):
        self.train, self.val, self.folds, self.inputs = train, val, folds, inputs
        self.oof_cache: dict[str, tuple[np.ndarray, list[str]]] = {}

    def _oof(self, config: ModelConfig):
        """Out-of-fold probabilities; scaling is applied afterwards, so it is not in the key."""
        key = config.replace(tune_scale_for=None).fingerprint()
        if key not in self.oof_cache:
            self.oof_cache[key] = out_of_fold_proba(config, self.train, self.folds)
        return self.oof_cache[key]

    def _cv(self, config: ModelConfig) -> tuple[list[float], float | None]:
        proba, labels = self._oof(config)
        y = self.train[TARGET].to_numpy()
        target = config.tune_scale_for
        if target is None:
            return fold_macro_f1(y, proba, self.folds, labels), None
        scores, _ = nested_scale_scores(y, proba, self.folds, labels, target)
        return scores, tune_scale(y, proba, labels, target)

    def run(self, name: str, config: ModelConfig) -> dict:
        scores, scale = self._cv(config)
        pipe = build_pipeline(config).fit(self.train, self.train[TARGET])
        validation = score(pipe, self.val, config, scale)
        train_pred = pipe.predict(self.train)
        return {
            "name": name, "fingerprint": config.fingerprint(), "config": config.to_dict(),
            "changes": {k: list(v) if isinstance(v, tuple) else v
                        for k, v in changed_fields(config).items()},
            "scale": scale, "inputs": self.inputs,
            "cv": {"folds": scores, "mean": round(float(np.mean(scores)), 4),
                   "std": round(float(np.std(scores)), 4)},
            "train_macro_f1": round(float(f1_score(
                self.train[TARGET], train_pred, labels=pipe.classes_.tolist(),
                average="macro", zero_division=0)), 4),
            "validation": validation,
        }
