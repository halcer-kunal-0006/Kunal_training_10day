"""Metric correctness on hand-computed cases, and misclassification output."""
import numpy as np
import pandas as pd
import pytest

from ticket_tuning.evaluate import compute_metrics, misclassified

LABELS = ["a", "b", "c"]
TRUE = ["a", "a", "a", "b", "b", "c"]
PRED = ["a", "a", "b", "b", "c", "c"]


def proba_for(pred):
    out = np.full((len(pred), 3), 0.1)
    for row, label in enumerate(pred):
        out[row, LABELS.index(label)] = 0.8
    return out


def test_confusion_matrix_rows_are_true_labels():
    m = compute_metrics(TRUE, PRED, proba_for(PRED), LABELS)
    assert m["confusion_matrix"] == [[2, 1, 0], [0, 1, 1], [0, 0, 1]]


def test_per_class_precision_recall():
    b = compute_metrics(TRUE, PRED, proba_for(PRED), LABELS)["per_class"]["b"]
    assert (b["precision"], b["recall"], b["support"]) == (0.5, 0.5, 2)
    assert (b["false_positives"], b["false_negatives"]) == (1, 1)


def test_macro_f1_is_unweighted():
    m = compute_metrics(TRUE, PRED, proba_for(PRED), LABELS)
    assert m["macro_f1"] == pytest.approx((0.8 + 0.5 + 2 / 3) / 3, abs=1e-4)


def test_perfect_ranking_gives_auc_one():
    assert compute_metrics(TRUE, TRUE, proba_for(TRUE), LABELS)["roc_auc_ovr_macro"] == 1.0


def test_auc_is_none_when_a_class_is_absent():
    y = ["a", "a", "b", "b"]
    assert compute_metrics(y, y, proba_for(y), LABELS)["roc_auc_ovr_macro"] is None


def test_auc_with_two_classes():
    y = ["a", "b", "a", "b"]
    proba = np.array([[.9, .1], [.2, .8], [.7, .3], [.4, .6]])
    assert compute_metrics(y, y, proba, ["a", "b"])["roc_auc_ovr_macro"] == 1.0


def test_never_predicted_class_scores_zero_without_warning():
    m = compute_metrics(TRUE, ["a"] * 6, proba_for(["a"] * 6), LABELS)
    assert m["per_class"]["c"]["precision"] == 0


def test_length_mismatch():
    with pytest.raises(ValueError, match="same length"):
        compute_metrics(TRUE, PRED[:-1], proba_for(PRED), LABELS)


def test_misclassified_has_only_errors_most_confident_first():
    df = pd.DataFrame({"ticket_id": ["1", "2", "3"], "subject": ["x"] * 3,
                       "description": ["y"] * 3, "category": ["a", "b", "c"]})
    proba = np.array([[.6, .3, .1], [.9, .05, .05], [.1, .7, .2]])
    out = misclassified(df, proba, LABELS)
    assert out["ticket_id"].tolist() == ["2", "3"]
    assert out["predicted"].tolist() == ["a", "b"]
    assert out["confidence"].tolist() == [0.9, 0.7]


def test_misclassified_can_be_empty():
    df = pd.DataFrame({"ticket_id": ["1"], "subject": ["x"], "description": ["y"], "category": ["a"]})
    assert misclassified(df, np.array([[.9, .05, .05]]), LABELS).empty
