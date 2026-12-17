"""Task C: every run against the baseline, with claims and costs in one table."""
from .verdict import tradeoffs, verdict

BASELINE_NAME = "baseline"
_HEADER = ("| Run | Change | CV macro-F1 | Val macro-F1 | Val acc Δ | Weakest class (recall) "
           "| Worst F1 drop | Verdict |")


def find_baseline(runs: list[dict]) -> dict:
    for run in runs:
        if run["name"] == BASELINE_NAME and not run["changes"]:
            return run
    raise ValueError("no baseline run in the log; run the experiments first")


def build_comparison(runs: list[dict]) -> dict:
    base = find_baseline(runs)
    ordered = [base] + [r for r in runs if r is not base]
    rows = []
    for run in ordered:
        is_base = run is base
        rows.append({
            "name": run["name"],
            "changes": run["changes"],
            "factors": len(run["changes"]),
            "cv_mean": run["cv"]["mean"], "cv_std": run["cv"]["std"],
            "cv_delta": round(run["cv"]["mean"] - base["cv"]["mean"], 4),
            "val_macro_f1": run["validation"]["macro_f1"],
            "val_delta": round(run["validation"]["macro_f1"] - base["validation"]["macro_f1"], 4),
            "verdict": "baseline" if is_base else verdict(run, base),
            "tradeoffs": tradeoffs(run, base),
        })
    return {"baseline": base["name"], "rows": rows}


def _change_text(row: dict) -> str:
    text = ", ".join(f"{k}={v}" for k, v in row["changes"].items()) or "—"
    return text + (" (multi-factor)" if row["factors"] > 1 else "")


def to_markdown(comparison: dict) -> str:
    lines = [_HEADER, "|" + "---|" * 8]
    for row in comparison["rows"]:
        t = row["tradeoffs"]
        drop = t["biggest_f1_drop"]
        lines.append(
            f"| {row['name']} | {_change_text(row)} | {row['cv_mean']:.4f} ± {row['cv_std']:.4f} "
            f"({row['cv_delta']:+.4f}) | {row['val_macro_f1']:.4f} ({row['val_delta']:+.4f}) "
            f"| {t['accuracy_delta']:+.4f} | {t['weakest_class']['class']} "
            f"({t['weakest_class']['recall']:.2f}) "
            f"| {'none' if drop is None else f'{drop['class']} {drop['delta']:+.2f}'} "
            f"| {row['verdict']} |")
    return "\n".join(lines) + "\n"
