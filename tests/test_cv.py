"""Grouped CV folds and out-of-fold probabilities."""
import numpy as np
import pandas as pd
import pytest

from ticket_tuning.cv import cv_folds, duplicate_groups, fold_macro_f1, out_of_fold_proba
from ticket_tuning.spec import BASELINE


def test_duplicate_text_shares_a_group_regardless_of_case_and_spacing():
    df = pd.DataFrame({"subject": ["a", "b", "c", None],
                       "description": ["Hello  World", "hello world", "other", None]})
    groups = duplicate_groups(df)
    assert groups[0] == groups[1] != groups[2]
    assert len(set(groups)) == 3


def test_rows_with_no_text_never_share_a_group():
    df = pd.DataFrame({"subject": [None, None, ""], "description": [None, "", ""]})
    assert len(set(duplicate_groups(df))) == 3


def test_folds_partition_rows_and_keep_duplicates_together(frame):
    frame = pd.concat([frame, frame.iloc[:10]], ignore_index=True)  # exact copies
    folds = cv_folds(frame, n_splits=3)
    held = np.concatenate([h for _, h in folds])
    assert sorted(held) == list(range(len(frame)))
    groups = duplicate_groups(frame)
    for fit, test in folds:
        assert not set(groups[fit]) & set(groups[test])


def test_too_few_distinct_tickets_per_class_fails_loudly(frame):
    small = frame.groupby("category").head(2)
    with pytest.raises(ValueError, match="at least 5"):
        cv_folds(small, n_splits=5)


def test_out_of_fold_proba_covers_every_row_once(frame):
    folds = cv_folds(frame, n_splits=3)
    proba, labels = out_of_fold_proba(BASELINE, frame, folds)
    assert labels == ["access", "billing", "bug"]
    assert proba.shape == (len(frame), 3)
    assert np.allclose(proba.sum(axis=1), 1)


def test_class_missing_from_a_fit_fold_gets_zero_probability(frame):
    """A fold that never saw a class must still return columns in label order."""
    rare = frame.copy()
    keep = rare["category"] != "bug"
    rare = pd.concat([rare[keep], rare[~keep].head(6)], ignore_index=True)
    fit = np.flatnonzero(rare["category"] != "bug")  # no 'bug' rows to learn from
    held = np.flatnonzero(rare["category"] == "bug")
    proba, labels = out_of_fold_proba(BASELINE, rare, [(fit, held)])
    assert labels == ["access", "billing", "bug"]
    assert (proba[held][:, 2] == 0).all()


def test_fold_macro_f1_scores_each_fold_on_its_own_rows():
    y = np.array(["a", "a", "b", "b"])
    proba = np.array([[.9, .1], [.2, .8], [.1, .9], [.1, .9]])  # row 1 is wrong
    folds = [(np.array([0, 1]), np.array([2, 3])), (np.array([2, 3]), np.array([0, 1]))]
    scores = fold_macro_f1(y, proba, folds, ["a", "b"])
    assert scores == [0.5, 0.3333]  # fold 0: 'b' perfect, absent 'a' scores 0; fold 1: a=2/3, b=0
