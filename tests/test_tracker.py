"""The experiment log: append-only JSONL with identity checks."""
import json

import pytest

from ticket_tuning.spec import BASELINE
from ticket_tuning.tracker import ExperimentLog

INPUTS = {"tickets.csv.gz": "aaa", "split.json": "bbb"}


def record(name="baseline", config=BASELINE, inputs=INPUTS, **extra):
    return {"name": name, "fingerprint": config.fingerprint(), "config": config.to_dict(),
            "inputs": inputs, **extra}


@pytest.fixture
def log(tmp_path):
    return ExperimentLog(tmp_path / "runs" / "experiments.jsonl")


def test_empty_or_missing_log_has_no_records(log):
    assert log.records() == []


def test_append_then_read_back_in_order(log):
    log.append(record("a"))
    log.append(record("b", BASELINE.replace(C=3.0)))
    assert [r["name"] for r in log.records()] == ["a", "b"]


def test_reusing_a_name_is_refused_even_with_a_new_config(log):
    log.append(record("a"))
    with pytest.raises(ValueError, match="already logged"):
        log.append(record("a", BASELINE.replace(C=3.0)))


def test_find_returns_done_run_and_none_for_new(log):
    log.append(record("a"))
    assert log.find("a", BASELINE, INPUTS)["name"] == "a"
    assert log.find("b", BASELINE, INPUTS) is None


def test_find_flags_a_name_whose_settings_changed(log):
    log.append(record("a"))
    with pytest.raises(ValueError, match="different settings"):
        log.find("a", BASELINE.replace(C=3.0), INPUTS)


def test_results_from_different_data_cannot_be_mixed(log):
    log.append(record("a"))
    with pytest.raises(ValueError, match="different data"):
        log.append(record("b", inputs={**INPUTS, "split.json": "ccc"}))


def test_corrupt_line_names_its_line_number(log):
    log.append(record("a"))
    with log.path.open("a") as fh:
        fh.write('{"name": "half-writ')
    with pytest.raises(ValueError, match="line 2"):
        log.records()


def test_record_without_a_name_is_rejected(log):
    with pytest.raises(ValueError, match="name"):
        log.append({"fingerprint": "x", "inputs": INPUTS})


def test_blank_lines_are_ignored(log):
    log.append(record("a"))
    with log.path.open("a") as fh:
        fh.write("\n\n")
    assert len(log.records()) == 1


def test_each_record_is_one_line(log):
    log.append(record("a", notes={"x": [1, 2]}))
    assert len(log.path.read_text().splitlines()) == 1
    assert json.loads(log.path.read_text())["notes"] == {"x": [1, 2]}


def test_find_refuses_to_reuse_a_run_made_on_other_data(log):
    log.append(record("a"))
    with pytest.raises(ValueError, match="different data"):
        log.find("a", BASELINE, {**INPUTS, "tickets.csv.gz": "changed"})
