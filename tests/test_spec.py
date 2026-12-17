"""ModelConfig: validation, identity and one-factor diffs."""
import pytest

from ticket_tuning.spec import BASELINE, ModelConfig, changed_fields


def test_baseline_matches_day9_settings():
    assert (BASELINE.min_df, BASELINE.ngram_range, BASELINE.C) == (2, (1, 2), 1.0)
    assert BASELINE.class_weight is None and BASELINE.tune_scale_for is None


@pytest.mark.parametrize("bad", [
    {"min_df": 0}, {"C": 0}, {"C": -1.0}, {"C": float("nan")},
    {"ngram_range": (2, 1)}, {"ngram_range": (0, 1)}, {"ngram_range": (1, 4)},
    {"class_weight": "heavy"}, {"tune_scale_for": ""},
])
def test_invalid_values_are_rejected(bad):
    with pytest.raises(ValueError):
        ModelConfig(**bad)


def test_round_trip_through_dict_keeps_identity():
    cfg = ModelConfig(ngram_range=(1, 3), C=3.0, class_weight="balanced")
    assert ModelConfig.from_dict(cfg.to_dict()) == cfg
    assert ModelConfig.from_dict(cfg.to_dict()).fingerprint() == cfg.fingerprint()


def test_from_dict_rejects_unknown_and_json_lists():
    with pytest.raises(ValueError, match="unknown"):
        ModelConfig.from_dict({"depth": 3})
    assert ModelConfig.from_dict({"ngram_range": [1, 1]}).ngram_range == (1, 1)


def test_fingerprint_changes_with_any_field():
    prints = {BASELINE.fingerprint()}
    for change in ({"min_df": 3}, {"C": 2.0}, {"use_categorical": False},
                   {"sublinear_tf": False}, {"class_weight": "balanced"},
                   {"tune_scale_for": "outage"}, {"ngram_range": (1, 1)}):
        prints.add(BASELINE.replace(**change).fingerprint())
    assert len(prints) == 8


def test_int_and_float_c_share_a_fingerprint():
    assert ModelConfig(C=1).fingerprint() == ModelConfig(C=1.0).fingerprint()


def test_changed_fields_lists_only_differences():
    assert changed_fields(BASELINE, BASELINE) == {}
    cfg = BASELINE.replace(C=3.0, min_df=1)
    assert changed_fields(cfg) == {"C": 3.0, "min_df": 1}
