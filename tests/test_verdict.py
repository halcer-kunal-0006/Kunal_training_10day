"""Judging a run against the baseline without over-claiming."""
from ticket_tuning.spec import BASELINE
from helpers import BASE, rec
from ticket_tuning.verdict import combined_config, tradeoffs, verdict


def test_gain_beyond_fold_noise_and_confirmed_on_validation_is_helped():
    assert verdict(rec(cv=0.83, val=0.82), BASE) == "helped"


def test_gain_inside_fold_noise_is_not_claimed():
    assert verdict(rec(cv=0.805, val=0.84), BASE) == "no evidence of improvement"


def test_cv_gain_that_validation_does_not_confirm_is_not_claimed():
    assert verdict(rec(cv=0.85, val=0.79), BASE) == "no evidence of improvement"


def test_clear_drop_is_hurt():
    assert verdict(rec(cv=0.70, val=0.70), BASE) == "hurt"


def test_zero_variance_baseline_still_needs_a_minimum_effect():
    flat = rec("baseline", std=0.0)
    assert verdict(rec(cv=0.8001, val=0.9), flat) == "no evidence of improvement"


def test_tradeoffs_expose_what_a_higher_score_hides():
    base = rec("baseline", acc=0.90, recalls=(0.9, 0.5), f1s=(0.9, 0.6))
    run = rec(acc=0.86, recalls=(0.8, 0.8), f1s=(0.8, 0.7))
    t = tradeoffs(run, base)
    assert t["accuracy_delta"] == -0.04
    assert t["weakest_class"] == {"class": "a", "recall": 0.8}
    assert t["biggest_f1_drop"] == {"class": "a", "delta": -0.1}


def test_no_f1_drop_is_reported_as_none():
    assert tradeoffs(rec(f1s=(0.9, 0.9)), BASE)["biggest_f1_drop"] is None


def test_combined_config_merges_helped_changes_and_keeps_best_per_field():
    runs = [
        BASE,
        rec("c3", cv=0.82, val=0.82, changes={"C": 3.0}),
        rec("c10", cv=0.84, val=0.83, changes={"C": 10.0}),
        rec("bal", cv=0.83, val=0.82, changes={"class_weight": "balanced"}),
        rec("bad", cv=0.70, val=0.70, changes={"min_df": 5}),
    ]
    assert combined_config(runs) == BASELINE.replace(C=10.0, class_weight="balanced")


def test_combined_config_is_none_when_nothing_helped():
    assert combined_config([BASE, rec("n", cv=0.801, val=0.8, changes={"C": 3.0})]) is None


def test_combined_config_converts_json_ngram_lists():
    runs = [BASE, rec("ng", cv=0.9, val=0.9, changes={"ngram_range": [1, 3]})]
    assert combined_config(runs).ngram_range == (1, 3)
