"""Task D: pick on validation evidence, then touch the test set exactly once."""
import json

import pytest

from helpers import BASE, rec
from ticket_tuning.final import evaluate_once, select
from ticket_tuning.spec import BASELINE

INPUTS = {"tickets.csv.gz": "a", "split.json": "b"}


def test_best_helped_run_wins_on_cv_score():
    runs = [BASE, rec("c3", cv=0.83, val=0.82, changes={"C": 3.0}),
            rec("c10", cv=0.85, val=0.83, changes={"C": 10.0})]
    name, reason = select(runs)
    assert name == "c10" and "helped" in reason


def test_unproven_changes_are_never_selected():
    name, reason = select([BASE, rec("n", cv=0.803, val=0.9, changes={"C": 3.0})])
    assert name == "baseline" and "no change" in reason.lower()


def test_ties_prefer_fewer_changes_then_name():
    a = rec("b_two", cv=0.85, val=0.83, changes={"C": 3.0, "min_df": 1})
    b = rec("z_one", cv=0.85, val=0.83, changes={"C": 3.0})
    c = rec("a_one", cv=0.85, val=0.83, changes={"min_df": 1})
    assert select([BASE, a, b, c])[0] == "a_one"


def _runs_for(config, name):
    run = {**rec(name, cv=0.9, val=0.9, changes={"C": 3.0}), "config": config.to_dict(),
           "scale": None, "inputs": INPUTS}
    base = {**BASE, "config": BASELINE.to_dict(), "scale": None, "inputs": INPUTS}
    return [base, run]


def test_test_set_is_scored_once_and_a_second_attempt_is_refused(parts, tmp_path):
    runs = _runs_for(BASELINE.replace(C=3.0), "c3")
    result = evaluate_once(runs, parts, INPUTS, tmp_path)
    assert result["selected"] == "c3" and result["baseline_test"] is not None
    assert result["test"]["rows"] == len(parts["test"])
    assert json.loads((tmp_path / "final.json").read_text())["selected"] == "c3"
    with pytest.raises(RuntimeError, match="already"):
        evaluate_once(runs, parts, INPUTS, tmp_path)


def test_selecting_the_baseline_scores_it_only_once(parts, tmp_path):
    base = {**BASE, "config": BASELINE.to_dict(), "scale": None, "inputs": INPUTS}
    result = evaluate_once([base], parts, INPUTS, tmp_path)
    assert result["selected"] == "baseline" and result["baseline_test"] is None


def test_changed_data_since_the_runs_blocks_test_scoring(parts, tmp_path):
    runs = _runs_for(BASELINE.replace(C=3.0), "c3")
    with pytest.raises(ValueError, match="data or split changed"):
        evaluate_once(runs, parts, {**INPUTS, "split.json": "zzz"}, tmp_path)
    assert not (tmp_path / "final.json").exists()


def test_selection_is_written_before_the_test_is_scored(parts, tmp_path):
    evaluate_once(_runs_for(BASELINE.replace(C=3.0), "c3"), parts, INPUTS, tmp_path)
    assert json.loads((tmp_path / "selection.json").read_text())["selected"] == "c3"


def test_a_tuned_scale_is_carried_into_the_final_model(parts, tmp_path):
    cfg = BASELINE.replace(tune_scale_for="bug")
    runs = _runs_for(cfg, "scaled")
    runs[1]["scale"] = 2.0
    result = evaluate_once(runs, parts, INPUTS, tmp_path)
    assert result["scale"] == 2.0


def test_a_crash_while_scoring_still_burns_the_test_set(parts, tmp_path, monkeypatch):
    runs = _runs_for(BASELINE.replace(C=3.0), "c3")

    def boom(*args, **kwargs):
        raise MemoryError("died after the test rows were touched")

    monkeypatch.setattr("ticket_tuning.final.score", boom)
    with pytest.raises(MemoryError):
        evaluate_once(runs, parts, INPUTS, tmp_path)
    monkeypatch.undo()
    with pytest.raises(RuntimeError, match="already"):
        evaluate_once(runs, parts, INPUTS, tmp_path)
