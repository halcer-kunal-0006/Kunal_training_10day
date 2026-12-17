"""Decide whether a run beat the baseline, and what it cost.

A run only "helped" if it gained more than the baseline's own fold-to-fold
noise on cross-validation AND the held-out validation set agrees.
"""
from .spec import BASELINE, ModelConfig

MIN_EFFECT = 0.005  # floor for the noise band, so zero-variance folds cannot make 0.0001 "real"
HELPED, HURT, UNPROVEN = "helped", "hurt", "no evidence of improvement"


def verdict(run: dict, base: dict) -> str:
    cv_delta = run["cv"]["mean"] - base["cv"]["mean"]
    val_delta = run["validation"]["macro_f1"] - base["validation"]["macro_f1"]
    noise = max(base["cv"]["std"], MIN_EFFECT)
    if cv_delta > noise and val_delta > 0:
        return HELPED
    if cv_delta < -noise and val_delta < 0:
        return HURT
    return UNPROVEN


def tradeoffs(run: dict, base: dict) -> dict:
    """What moved besides the headline metric: accuracy, the weakest class, the worst loss."""
    mine, theirs = run["validation"], base["validation"]
    weakest = min(mine["per_class"], key=lambda c: (mine["per_class"][c]["recall"], c))
    drops = {c: round(m["f1"] - theirs["per_class"][c]["f1"], 4)
             for c, m in mine["per_class"].items()}
    worst = min(drops, key=lambda c: (drops[c], c))
    return {
        "accuracy_delta": round(mine["accuracy"] - theirs["accuracy"], 4),
        "weakest_class": {"class": weakest, "recall": mine["per_class"][weakest]["recall"]},
        "biggest_f1_drop": {"class": worst, "delta": drops[worst]} if drops[worst] < 0 else None,
    }


def combined_config(runs: list[dict]) -> ModelConfig | None:
    """Baseline plus every helped single-factor change, best CV score per field.

    Returns None when nothing helped. The result is a multi-factor run and must
    be reported as one, not credited to any single change.
    """
    base = next(r for r in runs if not r["changes"])
    best: dict[str, dict] = {}
    for run in runs:
        if len(run["changes"]) != 1 or verdict(run, base) != HELPED:
            continue
        (field,) = run["changes"]
        if field not in best or run["cv"]["mean"] > best[field]["cv"]["mean"]:
            best[field] = run
    if not best:
        return None
    merged = {f: v for run in best.values() for f, v in run["changes"].items()}
    return BASELINE.replace(**{f: tuple(v) if f == "ngram_range" else v
                               for f, v in merged.items()})
