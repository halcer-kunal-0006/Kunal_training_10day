"""Task A: where does the baseline fail, and is it a bias or a variance problem?"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .config import SEED, TARGET
from .cv import Folds, fold_macro_f1, out_of_fold_proba
from .evaluate import compute_metrics
from .pipeline import build_pipeline
from .spec import BASELINE

OVERFIT_GAP = 0.10   # train minus validation macro-F1 above this is a variance problem
UNDERFIT_SCORE = 0.70  # both scores below this is a bias problem
PLATEAU_GAIN = 0.01  # validation gain on the last curve step that still counts as rising
FRACTIONS = (0.1, 0.2, 0.4, 0.6, 0.8, 1.0)


def classify_fit(train_f1: float, val_f1: float) -> str:
    if train_f1 - val_f1 > OVERFIT_GAP:
        return "overfitting (high variance): train score far above validation"
    if max(train_f1, val_f1) < UNDERFIT_SCORE:
        return "underfitting (high bias): both scores are low"
    return "reasonable fit: small gap and usable scores; remaining errors are class-specific"


def curve_trend(curve: list[dict]) -> str:
    """Whether validation score was still climbing over the last step of the learning curve."""
    if len(curve) < 3:
        return "too few learning-curve points to judge"
    gain = curve[-1]["val_macro_f1"] - curve[-2]["val_macro_f1"]
    if gain >= PLATEAU_GAIN:
        return f"still rising (+{gain:.3f} over the last step): more data or regularization may help"
    return f"plateaued (+{gain:.3f} over the last step): more data alone is unlikely to help"


def subsample(df: pd.DataFrame, fraction: float) -> pd.DataFrame:
    """Stratified, seeded subsample that keeps at least one row of every class."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    df = df.reset_index(drop=True)  # positional lookup below needs a unique index
    return (df.groupby(TARGET, group_keys=False)
              .apply(lambda g: g.sample(n=max(1, round(len(g) * fraction)), random_state=SEED),
                     include_groups=False)
              .pipe(lambda rows: df.loc[rows.index]))


def _macro_f1(pipe, df: pd.DataFrame, labels: list[str]) -> float:
    return round(float(f1_score(df[TARGET], pipe.predict(df), labels=labels,
                                average="macro", zero_division=0)), 4)


def learning_curve(train: pd.DataFrame, val: pd.DataFrame,
                   fractions: tuple[float, ...] = FRACTIONS) -> list[dict]:
    """Train/validation macro-F1 as the training set grows. Val is always the full set."""
    labels = sorted(train[TARGET].unique())
    points = []
    for fraction in fractions:
        part = subsample(train, fraction)
        pipe = build_pipeline(BASELINE).fit(part, part[TARGET])
        points.append({"fraction": fraction, "rows": len(part),
                       "train_macro_f1": _macro_f1(pipe, part, labels),
                       "val_macro_f1": _macro_f1(pipe, val, labels)})
    return points


def top_confusions(matrix, labels: list[str], k: int = 5) -> list[dict]:
    cells = [{"actual": labels[i], "predicted": labels[j], "count": int(n)}
             for i, row in enumerate(matrix) for j, n in enumerate(row) if i != j and n > 0]
    return sorted(cells, key=lambda c: (-c["count"], c["actual"], c["predicted"]))[:k]


def diagnose(train: pd.DataFrame, val: pd.DataFrame, folds: Folds,
             fractions: tuple[float, ...] = FRACTIONS) -> dict:
    pipe = build_pipeline(BASELINE).fit(train, train[TARGET])
    labels = pipe.classes_.tolist()
    proba = pipe.predict_proba(val)
    metrics = compute_metrics(val[TARGET].tolist(), np.asarray(labels)[proba.argmax(axis=1)].tolist(),
                              proba, labels)
    oof, oof_labels = out_of_fold_proba(BASELINE, train, folds)
    cv_scores = fold_macro_f1(train[TARGET].to_numpy(), oof, folds, oof_labels)
    train_f1, val_f1 = _macro_f1(pipe, train, labels), metrics["macro_f1"]
    curve = learning_curve(train, val, fractions)
    return {
        "train_macro_f1": train_f1,
        "cv_macro_f1": {"mean": round(float(np.mean(cv_scores)), 4),
                        "std": round(float(np.std(cv_scores)), 4)},
        "val_macro_f1": val_f1,
        "gap": round(train_f1 - val_f1, 4),
        "assessment": classify_fit(train_f1, val_f1),
        "learning_curve": curve,
        "curve_trend": curve_trend(curve),
        "per_class": metrics["per_class"],
        "top_confusions": top_confusions(metrics["confusion_matrix"], labels),
    }
