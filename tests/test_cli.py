"""Command line behaviour: exit codes and readable errors, never tracebacks."""
import pytest

from ticket_tuning.cli import main


def args(command, data_dir, reports):
    return [command, "--data", str(data_dir), "--reports", str(reports)]


def test_full_workflow_through_the_cli(data_dir, tmp_path, capsys):
    reports = tmp_path / "r"
    for command in ("diagnose", "run", "compare", "final"):
        assert main(args(command, data_dir, reports)) == 0
    out = capsys.readouterr().out
    assert "assessment" in out and "| Run" in out and "TEST" in out


def test_second_final_call_exits_nonzero_with_a_message(data_dir, tmp_path, capsys):
    reports = tmp_path / "r"
    for command in ("run", "final"):
        main(args(command, data_dir, reports))
    capsys.readouterr()
    assert main(args("final", data_dir, reports)) == 1
    assert "already scored" in capsys.readouterr().err


def test_missing_data_is_a_clean_error(tmp_path, capsys):
    assert main(args("run", tmp_path / "nowhere", tmp_path / "r")) == 1
    assert capsys.readouterr().err.startswith("error:")


def test_unknown_command_is_rejected_by_argparse():
    with pytest.raises(SystemExit):
        main(["tune"])


def test_extra_command_parses_field_values(data_dir, tmp_path, capsys):
    reports = tmp_path / "r"
    argv = ["extra", "pair", "ngram_range=[1,1]", "class_weight=balanced",
            "--data", str(data_dir), "--reports", str(reports)]
    assert main(argv) == 0
    assert "pair" in capsys.readouterr().out
    assert main(["extra", "x", "oops", "--data", str(data_dir), "--reports", str(reports)]) == 1
