"""End to end on the small fixture: run, resume, compare, final."""
import json

import pandas as pd
import pytest

from ticket_tuning import runner
from ticket_tuning.experiments import single_factor_grid

EXPECTED = 1 + len(single_factor_grid("access"))  # baseline + one-factor runs (+ optional combined)


@pytest.fixture
def reports(tmp_path):
    return tmp_path / "reports"


def test_run_logs_baseline_first_then_every_one_factor_run(data_dir, reports):
    records = runner.run_experiments(data_dir, reports)
    assert records[0]["name"] == "baseline" and records[0]["changes"] == {}
    names = [r["name"] for r in records]
    assert len(names) == len(set(names)) and len(names) in (EXPECTED, EXPECTED + 1)
    lines = (reports / "experiments.jsonl").read_text().splitlines()
    assert len(lines) == len(records)


def test_rerun_resumes_without_repeating_or_changing_results(data_dir, reports):
    first = runner.run_experiments(data_dir, reports)
    second = runner.run_experiments(data_dir, reports)
    assert first == second
    assert len((reports / "experiments.jsonl").read_text().splitlines()) == len(first)


def test_run_never_reads_test_rows(data_dir, reports, monkeypatch):
    """Corrupting every test row must not change a single logged number."""
    clean = runner.run_experiments(data_dir, reports)
    frame = pd.read_csv(data_dir / "tickets.csv.gz")
    test_ids = json.loads((data_dir / "split.json").read_text())["test"]
    frame.loc[frame["ticket_id"].isin(test_ids), "category"] = "billing"
    frame.to_csv(data_dir / "tickets.csv.gz", index=False)
    (reports / "experiments.jsonl").unlink()
    dirty = runner.run_experiments(data_dir, reports)
    strip = lambda rs: [{k: v for k, v in r.items() if k != "inputs"} for r in rs]  # noqa: E731
    assert strip(clean) == strip(dirty)


def test_changed_data_between_runs_is_refused(data_dir, reports):
    runner.run_experiments(data_dir, reports)
    frame = pd.read_csv(data_dir / "tickets.csv.gz")
    frame.loc[0, "subject"] = "edited"
    frame.to_csv(data_dir / "tickets.csv.gz", index=False)
    with pytest.raises(ValueError, match="different data"):
        runner.run_experiments(data_dir, reports)


def test_missing_input_file_is_a_clear_error(tmp_path):
    with pytest.raises(ValueError, match="input file not found"):
        runner.inputs_fingerprint(tmp_path)


def test_diagnose_writes_a_report(data_dir, reports):
    report = runner.run_diagnosis(data_dir, reports)
    saved = json.loads((reports / "diagnosis.json").read_text())
    assert saved["assessment"] == report["assessment"]


def test_compare_then_final_complete_the_workflow_and_lock_the_test_set(data_dir, reports):
    runner.run_experiments(data_dir, reports)
    comparison = runner.run_comparison(reports)
    assert comparison["rows"][0]["verdict"] == "baseline"
    assert (reports / "comparison.md").read_text().startswith("| Run")
    result = runner.run_final(data_dir, reports)
    assert result["test"]["rows"] > 0
    with pytest.raises(RuntimeError, match="already"):
        runner.run_final(data_dir, reports)


def test_compare_before_run_is_a_clear_error(reports):
    with pytest.raises(ValueError, match="run the experiments first"):
        runner.run_comparison(reports)


def test_extra_run_is_logged_like_any_other_and_resumes(data_dir, reports):
    runner.run_experiments(data_dir, reports)
    rec = runner.run_extra(data_dir, reports, "pair", {"ngram_range": [1, 1], "class_weight": "balanced"})
    assert rec["changes"] == {"ngram_range": [1, 1], "class_weight": "balanced"}
    assert runner.run_extra(data_dir, reports, "pair", {"ngram_range": [1, 1],
                                                       "class_weight": "balanced"}) == rec
    with pytest.raises(ValueError, match="different settings"):
        runner.run_extra(data_dir, reports, "pair", {"class_weight": "balanced"})


def test_extra_run_rejects_unknown_fields_and_never_scores_test(data_dir, reports):
    with pytest.raises(ValueError, match="unknown"):
        runner.run_extra(data_dir, reports, "bad", {"depth": 3})
    runner.run_extra(data_dir, reports, "ok", {"C": 3.0})
    assert not (reports / "final.json").exists()
