"""Synthetic experiment records for judging/compare tests."""


def rec(name="x", cv=0.80, std=0.01, val=0.80, acc=0.85, recalls=(0.8, 0.8), f1s=(0.8, 0.8),
        changes=None):
    labels = ["a", "b"]
    per_class = {c: {"recall": r, "f1": f} for c, r, f in zip(labels, recalls, f1s)}
    return {"name": name, "cv": {"mean": cv, "std": std}, "changes": changes or {},
            "validation": {"macro_f1": val, "accuracy": acc, "per_class": per_class}}


BASE = rec("baseline")
