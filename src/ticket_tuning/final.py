"""Task D: choose on validation evidence, then score the test rows exactly once."""
import json
from pathlib import Path

import pandas as pd

from .compare import find_baseline
from .config import TARGET
from .experiments import score
from .pipeline import build_pipeline
from .spec import ModelConfig
from .verdict import HELPED, verdict

SELECTION_FILE, FINAL_FILE = "selection.json", "final.json"


def select(runs: list[dict]) -> tuple[str, str]:
    """Best CV score among runs that beat the baseline's noise AND held up on validation.

    If nothing qualifies the baseline stays: an unproven change is not shipped.
    Ties go to the run with fewer changes, then to the name.
    """
    base = find_baseline(runs)
    helped = [r for r in runs if r is not base and verdict(r, base) == HELPED]
    if not helped:
        return base["name"], "no change beat the baseline beyond fold noise and validation; keeping the baseline"
    best = min(helped, key=lambda r: (-r["cv"]["mean"], -r["validation"]["macro_f1"],
                                      len(r["changes"]), r["name"]))
    return best["name"], (f"'{best['name']}' helped: highest CV macro-F1 ({best['cv']['mean']}) "
                          f"among runs confirmed on validation")


def _fit(run: dict, fit_df: pd.DataFrame):
    config = ModelConfig.from_dict(run["config"])
    return config, build_pipeline(config).fit(fit_df, fit_df[TARGET])


def _write(payload: dict, path: Path) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n")


def _take_test_lock(path: Path) -> None:
    """Create the result file before scoring, so even a crash or a race cannot allow a second look."""
    try:
        path.open("x").close()
    except FileExistsError:
        raise RuntimeError(f"the test set was already scored ({path})") from None


def evaluate_once(runs: list[dict], parts: dict[str, pd.DataFrame], inputs: dict,
                  reports: Path) -> dict:
    """Select, record the choice, then score the test rows. A second call is refused."""
    reports = Path(reports)
    final_path = reports / FINAL_FILE
    if final_path.exists():
        raise RuntimeError(f"the test set was already scored ({final_path}); results from "
                           "repeated test looks are not trustworthy. Delete it only to start over")
    base = find_baseline(runs)
    if any(r["inputs"] != inputs for r in runs):
        raise ValueError("data or split changed since the experiments ran; rerun them")

    name, reason = select(runs)
    chosen = next(r for r in runs if r["name"] == name)
    reports.mkdir(parents=True, exist_ok=True)
    _write({"selected": name, "reason": reason, "inputs": inputs}, reports / SELECTION_FILE)

    fit_df = pd.concat([parts["train"], parts["val"]], ignore_index=True)
    contenders = {name: chosen} if chosen is base else {name: chosen, base["name"]: base}
    fitted = {n: _fit(run, fit_df) for n, run in contenders.items()}
    test = parts["test"]
    _take_test_lock(final_path)
    scores = {n: score(pipe, test, config, contenders[n]["scale"])
              for n, (config, pipe) in fitted.items()}

    baseline_test = None if chosen is base else scores[base["name"]]
    delta = None if baseline_test is None else round(
        scores[name]["macro_f1"] - baseline_test["macro_f1"], 4)
    result = {"selected": name, "reason": reason, "scale": chosen["scale"],
              "fitted_on": "train + val", "test": scores[name], "baseline_test": baseline_test,
              "macro_f1_delta_vs_baseline": delta,
              "caveat": "one test measurement, no confidence interval; small deltas may be noise"}
    _write(result, final_path)
    return result
