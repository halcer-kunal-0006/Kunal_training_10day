"""Rescaling one class's probability, tuned only on out-of-fold predictions."""
import numpy as np
import pytest

from ticket_tuning.scaling import nested_scale_scores, scale_proba, tune_scale

LABELS = ["a", "b"]


def test_scaling_boosts_one_class_and_renormalizes():
    proba = np.array([[0.6, 0.4], [0.9, 0.1]])
    scaled = scale_proba(proba, LABELS, "b", 2.0)
    assert np.allclose(scaled.sum(axis=1), 1)
    assert scaled.argmax(axis=1).tolist() == [1, 0]  # only the borderline row flips


def test_scaling_by_one_changes_nothing():
    proba = np.array([[0.6, 0.4]])
    assert np.allclose(scale_proba(proba, LABELS, "b", 1.0), proba)


def test_unknown_class_and_bad_factor_are_rejected():
    proba = np.array([[0.6, 0.4]])
    with pytest.raises(ValueError, match="not among"):
        scale_proba(proba, LABELS, "z", 2.0)
    with pytest.raises(ValueError, match="positive"):
        scale_proba(proba, LABELS, "b", 0.0)


def test_tune_picks_the_factor_that_recovers_the_rare_class():
    y = np.array(["a"] * 6 + ["b"] * 3)
    proba = np.array([[.9, .1]] * 6 + [[.65, .35]] * 3)  # b is always under-called
    assert tune_scale(y, proba, LABELS, "b") > 1.5


def test_tune_prefers_no_change_when_scaling_does_not_help():
    y = np.array(["a", "a", "b", "b"])
    proba = np.array([[.9, .1], [.8, .2], [.1, .9], [.2, .8]])
    assert tune_scale(y, proba, LABELS, "b") == 1.0


def test_tune_rejects_nan_probabilities():
    with pytest.raises(ValueError, match="NaN"):
        tune_scale(np.array(["a"]), np.array([[np.nan, np.nan]]), LABELS, "b")


def test_nested_scores_tune_on_other_folds_only():
    y = np.array(["a"] * 6 + ["b"] * 6)
    proba = np.array([[.9, .1]] * 6 + [[.65, .35]] * 6)
    folds = [(np.r_[3:6, 9:12], np.r_[0:3, 6:9]), (np.r_[0:3, 6:9], np.r_[3:6, 9:12])]
    scores, factors = nested_scale_scores(y, proba, folds, LABELS, "b")
    assert len(scores) == 2 and all(s > 0.9 for s in scores)
    assert all(f > 1.5 for f in factors)
