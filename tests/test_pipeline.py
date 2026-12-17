"""build_pipeline turns a ModelConfig into a fitted-able sklearn pipeline."""
import numpy as np
import pandas as pd

from ticket_tuning.pipeline import build_pipeline
from ticket_tuning.spec import BASELINE


def _fit(frame, cfg):
    return build_pipeline(cfg).fit(frame, frame["category"])


def test_settings_reach_the_vectorizer_and_classifier(frame):
    cfg = BASELINE.replace(min_df=1, ngram_range=(1, 1), sublinear_tf=False,
                           C=7.0, class_weight="balanced")
    pipe = _fit(frame, cfg)
    tfidf = pipe.named_steps["features"].named_transformers_["text"].named_steps["tfidf"]
    model = pipe.named_steps["model"]
    assert (tfidf.min_df, tfidf.ngram_range, tfidf.sublinear_tf) == (1, (1, 1), False)
    assert (model.alpha, model.class_weight) == (1 / 7.0, "balanced")


def test_dropping_categoricals_removes_their_block(frame):
    def blocks(cfg):
        return {name for name, *_ in _fit(frame, cfg).named_steps["features"].transformers_
                if name != "remainder"}
    assert blocks(BASELINE) == {"text", "categorical"}
    assert blocks(BASELINE.replace(use_categorical=False)) == {"text"}


def test_predicts_proba_rows_that_sum_to_one(frame):
    proba = _fit(frame, BASELINE).predict_proba(frame)
    assert proba.shape == (len(frame), 3)
    assert np.allclose(proba.sum(axis=1), 1)


def test_missing_text_and_unseen_categories_do_not_crash(frame):
    pipe = _fit(frame, BASELINE)
    odd = pd.DataFrame({"subject": [None, "crash"], "description": [np.nan, ""],
                        "channel": ["fax", None], "customer_tier": [None, "gold"]})
    assert len(pipe.predict(odd)) == 2


def test_same_config_gives_identical_predictions(frame):
    first = _fit(frame, BASELINE).predict_proba(frame)
    second = _fit(frame, BASELINE).predict_proba(frame)
    assert np.array_equal(first, second)
