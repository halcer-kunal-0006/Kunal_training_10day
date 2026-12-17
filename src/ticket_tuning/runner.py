"""The four stages. Only run_final is allowed to look at the test rows."""
import hashlib
import json
from pathlib import Path

from threadpoolctl import threadpool_limits

from .compare import build_comparison, to_markdown
from .config import DATA_FILE, SPLIT_FILE
from .cv import cv_folds
from .data import load_dataset, load_split
from .diagnose import diagnose
from .experiments import Evaluator, rarest_class, single_factor_grid
from .final import evaluate_once
from .spec import BASELINE, ModelConfig
from .tracker import ExperimentLog
from .verdict import combined_config

LOG_FILE = "experiments.jsonl"
COMBINED = "combined"


def inputs_fingerprint(data_dir: Path) -> dict[str, str]:
    hashes = {}
    for name in (DATA_FILE, SPLIT_FILE):
        path = Path(data_dir) / name
        if not path.is_file():
            raise ValueError(f"input file not found: {path}")
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def _load_parts(data_dir: Path) -> dict:
    return load_split(load_dataset(Path(data_dir) / DATA_FILE), Path(data_dir) / SPLIT_FILE)


def _train_val(data_dir: Path):
    parts = _load_parts(data_dir)
    return parts["train"], parts["val"]  # the test frame goes out of scope here


def _write_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


# Small matrices: multi-threaded BLAS costs more than it saves.
@threadpool_limits.wrap(limits=1)
def run_diagnosis(data_dir, reports_dir) -> dict:
    train, val = _train_val(Path(data_dir))
    report = diagnose(train, val, cv_folds(train))
    _write_json(report, Path(reports_dir) / "diagnosis.json")
    return report


@threadpool_limits.wrap(limits=1)
def run_experiments(data_dir, reports_dir) -> list[dict]:
    """Baseline, every one-factor run, then one combination. Finished runs are skipped."""
    data_dir, reports = Path(data_dir), Path(reports_dir)
    inputs = inputs_fingerprint(data_dir)
    train, val = _train_val(data_dir)
    evaluator, log = Evaluator(train, val, cv_folds(train), inputs), ExperimentLog(reports / LOG_FILE)

    def ensure(name: str, config: ModelConfig) -> dict:
        done = log.find(name, config, inputs)
        if done is None:
            done = evaluator.run(name, config)
            log.append(done)
        return done

    for name, config in [("baseline", BASELINE), *single_factor_grid(rarest_class(train))]:
        ensure(name, config)
    combo = combined_config(log.records())
    if combo is not None:
        ensure(COMBINED, combo)
    return log.records()


@threadpool_limits.wrap(limits=1)
def run_extra(data_dir, reports_dir, name: str, changes: dict) -> dict:
    """Log one extra run: the baseline with the given fields changed. Never touches test."""
    data_dir, reports = Path(data_dir), Path(reports_dir)
    config = ModelConfig.from_dict({**BASELINE.to_dict(), **changes})
    inputs, log = inputs_fingerprint(data_dir), ExperimentLog(reports / LOG_FILE)
    done = log.find(name, config, inputs)
    if done is None:
        train, val = _train_val(data_dir)
        done = Evaluator(train, val, cv_folds(train), inputs).run(name, config)
        log.append(done)
    return done


def run_comparison(reports_dir) -> dict:
    reports = Path(reports_dir)
    comparison = build_comparison(ExperimentLog(reports / LOG_FILE).records())
    _write_json(comparison, reports / "comparison.json")
    (reports / "comparison.md").write_text(to_markdown(comparison))
    return comparison


@threadpool_limits.wrap(limits=1)
def run_final(data_dir, reports_dir) -> dict:
    data_dir, reports = Path(data_dir), Path(reports_dir)
    runs = ExperimentLog(reports / LOG_FILE).records()
    return evaluate_once(runs, _load_parts(data_dir), inputs_fingerprint(data_dir), reports)
