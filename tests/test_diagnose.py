"""Bias/variance diagnosis of the baseline."""
import pytest

from ticket_tuning.diagnose import (classify_fit, diagnose, learning_curve, subsample,
                                    top_confusions)
from ticket_tuning.cv import cv_folds


def test_large_train_val_gap_means_overfitting():
    assert classify_fit(train_f1=1.0, val_f1=0.80).startswith("overfitting")


def test_low_scores_with_small_gap_mean_underfitting():
    assert classify_fit(train_f1=0.60, val_f1=0.58).startswith("underfitting")


def test_good_scores_and_small_gap_are_a_reasonable_fit():
    assert classify_fit(train_f1=0.90, val_f1=0.86).startswith("reasonable")


def test_gap_check_wins_when_both_conditions_hold():
    assert classify_fit(train_f1=0.95, val_f1=0.60).startswith("overfitting")


def test_subsample_is_stratified_seeded_and_never_drops_a_class(frame):
    small = subsample(frame, 0.05)
    assert set(small["category"]) == set(frame["category"])
    assert subsample(frame, 0.5).equals(subsample(frame, 0.5))
    assert len(subsample(frame, 1.0)) == len(frame)


@pytest.mark.parametrize("bad", [0, -0.1, 1.5])
def test_subsample_rejects_bad_fractions(frame, bad):
    with pytest.raises(ValueError, match="fraction"):
        subsample(frame, bad)


def test_top_confusions_rank_off_diagonal_cells_only():
    matrix = [[5, 3, 0], [1, 4, 0], [0, 0, 9]]
    assert top_confusions(matrix, ["a", "b", "c"], k=5) == [
        {"actual": "a", "predicted": "b", "count": 3},
        {"actual": "b", "predicted": "a", "count": 1}]


def test_learning_curve_grows_the_training_set(parts):
    train, val = parts["train"].reset_index(drop=True), parts["val"]
    curve = learning_curve(train, val, fractions=(0.3, 1.0))
    assert [p["fraction"] for p in curve] == [0.3, 1.0]
    assert curve[0]["rows"] < curve[1]["rows"] == len(train)
    assert all(0 <= p[k] <= 1 for p in curve for k in ("train_macro_f1", "val_macro_f1"))


def test_diagnose_report_has_every_section(parts):
    train, val = parts["train"].reset_index(drop=True), parts["val"]
    report = diagnose(train, val, cv_folds(train, 3), fractions=(0.5, 1.0))
    assert {"train_macro_f1", "cv_macro_f1", "val_macro_f1", "gap", "assessment",
            "learning_curve", "per_class", "top_confusions"} <= set(report)
    assert report["gap"] == round(report["train_macro_f1"] - report["val_macro_f1"], 4)


def test_subsample_tolerates_a_duplicated_index(frame):
    dup = frame.copy()
    dup.index = [0] * len(dup)
    assert len(subsample(dup, 0.5)) == len(subsample(frame, 0.5))


def test_curve_trend_says_whether_more_data_would_still_help():
    from ticket_tuning.diagnose import curve_trend
    rising = [{"val_macro_f1": 0.60}, {"val_macro_f1": 0.70}, {"val_macro_f1": 0.75}]
    flat = [{"val_macro_f1": 0.80}, {"val_macro_f1": 0.84}, {"val_macro_f1": 0.845}]
    assert curve_trend(rising).startswith("still rising")
    assert curve_trend(flat).startswith("plateaued")
    assert curve_trend(flat[:1]).startswith("too few")
