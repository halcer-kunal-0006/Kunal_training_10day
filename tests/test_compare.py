"""The comparison table: every run against the baseline, claims and costs side by side."""
import pytest

from ticket_tuning.compare import build_comparison, to_markdown
from helpers import BASE, rec


def runs():
    return [BASE,
            rec("good", cv=0.84, val=0.83, acc=0.80, recalls=(0.9, 0.9), f1s=(0.85, 0.8),
                changes={"C": 10.0}),
            rec("flat", cv=0.801, val=0.80, changes={"min_df": 3})]


def test_rows_carry_verdicts_and_the_baseline_is_first():
    table = build_comparison(runs())
    assert [r["name"] for r in table["rows"]] == ["baseline", "good", "flat"]
    assert [r["verdict"] for r in table["rows"]] == ["baseline", "helped", "no evidence of improvement"]
    assert table["rows"][1]["cv_delta"] == 0.04


def test_missing_baseline_is_an_error():
    with pytest.raises(ValueError, match="baseline"):
        build_comparison(runs()[1:])


def test_multi_factor_runs_are_flagged_so_they_are_not_credited_to_one_change():
    combo = rec("combined", cv=0.85, val=0.84, changes={"C": 10.0, "min_df": 1})
    row = build_comparison([BASE, combo])["rows"][1]
    assert row["factors"] == 2


def test_markdown_lists_each_run_with_its_verdict_and_costs():
    text = to_markdown(build_comparison(runs()))
    assert len(text.splitlines()) == 5  # header, rule and three runs
    assert "good" in text and "helped" in text and "-0.0500" in text  # accuracy cost shown
