"""Evaluator: one config in, one auditable record out."""
import pytest

from ticket_tuning.cv import cv_folds
from ticket_tuning.experiments import Evaluator, rarest_class, single_factor_grid
from ticket_tuning.spec import BASELINE, changed_fields

INPUTS = {"tickets.csv.gz": "a", "split.json": "b"}


@pytest.fixture
def evaluator(parts):
    train = parts["train"].reset_index(drop=True)
    return Evaluator(train, parts["val"].reset_index(drop=True), cv_folds(train, 3), INPUTS)


def test_record_has_everything_needed_to_audit_a_run(evaluator):
    rec = evaluator.run("baseline", BASELINE)
    assert rec["name"] == "baseline" and rec["fingerprint"] == BASELINE.fingerprint()
    assert rec["changes"] == {} and rec["scale"] is None and rec["inputs"] == INPUTS
    assert len(rec["cv"]["folds"]) == 3
    assert set(rec["validation"]["per_class"]) == {"access", "billing", "bug"}
    assert 0 <= rec["train_macro_f1"] <= 1


def test_same_config_and_seed_reproduce_identical_metrics(parts):
    train = parts["train"].reset_index(drop=True)
    folds = cv_folds(train, 3)
    first = Evaluator(train, parts["val"], folds, INPUTS).run("a", BASELINE)
    second = Evaluator(train, parts["val"], folds, INPUTS).run("a", BASELINE)
    assert first == second


def test_changes_lists_only_what_differs_from_baseline(evaluator):
    rec = evaluator.run("heavier", BASELINE.replace(C=10.0))
    assert rec["changes"] == {"C": 10.0}


def test_scaled_run_tunes_a_factor_and_reuses_the_unscaled_cv(evaluator):
    evaluator.run("baseline", BASELINE)
    rec = evaluator.run("scaled", BASELINE.replace(tune_scale_for="bug"))
    assert rec["scale"] > 0
    assert len(evaluator.oof_cache) == 1


def test_scaling_an_unknown_class_fails_loudly(evaluator):
    with pytest.raises(ValueError, match="not among"):
        evaluator.run("bad", BASELINE.replace(tune_scale_for="outage"))


def test_every_grid_entry_changes_exactly_one_factor():
    grid = single_factor_grid("outage")
    assert grid and len({name for name, _ in grid}) == len(grid)
    assert all(len(changed_fields(cfg)) == 1 for _, cfg in grid)
    assert BASELINE not in [cfg for _, cfg in grid]


def test_rarest_class_is_by_count_with_alphabetical_ties(frame):
    assert rarest_class(frame) == "access"  # three-way tie
    assert rarest_class(frame[frame["category"] != "access"].iloc[:-10]) in {"billing", "bug"}
    skewed = frame.drop(frame[frame["category"] == "bug"].index[:5])
    assert rarest_class(skewed) == "bug"


def test_run_names_are_readable_and_filename_safe():
    names = [name for name, _ in single_factor_grid("outage")]
    assert "ngram_range=1-3" in names and "C=0p3" in names
    assert not any(" " in n or "/" in n for n in names)
