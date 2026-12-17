# Day 10: Improving the ticket-routing baseline

Day 9 routed support tickets to six queues with TF-IDF + logistic regression
(test macro-F1 0.820). This project tries to improve it through controlled
experiments, and only claims what the evidence supports.

## Run it

```bash
./run.sh          # creates .venv, runs the tests, then all four stages (~40 s)
```

Or step by step:

```bash
export PYTHONPATH=src
.venv/bin/pytest                                # 136 tests
.venv/bin/python -m ticket_tuning.cli diagnose  # Task A: bias/variance, learning curve
.venv/bin/python -m ticket_tuning.cli run       # Task B: 16 logged experiments (resumable)
.venv/bin/python -m ticket_tuning.cli compare   # Task C: comparison table + verdicts
.venv/bin/python -m ticket_tuning.cli final     # Task D: pick, then score test ONCE
.venv/bin/python -m ticket_tuning.cli extra NAME field=value ...  # log one more run (never touches test)
```

Python 3.14, packages pinned in `requirements.txt`. Data and the time-based
split are copied unchanged from Day 9 (same SHA-256 hashes).

## How it is built

| Module | Job |
|---|---|
| `spec.py` | `ModelConfig`: every tunable knob, validated, with a fingerprint |
| `pipeline.py` | one pipeline builder driven by a config |
| `cv.py` | grouped, stratified 5-fold CV; out-of-fold probabilities |
| `scaling.py` | rare-class threshold shift, tuned on out-of-fold data with nested scoring |
| `experiments.py` | the one-factor grid and the `Evaluator` that produces a record |
| `tracker.py` | append-only JSONL log; refuses reused names and changed data |
| `verdict.py` | "helped / hurt / no evidence", trade-offs, combination |
| `compare.py` | the Task C table |
| `diagnose.py` | Task A |
| `final.py` | selection and the single, locked test evaluation |
| `runner.py`, `cli.py` | orchestration |

## Rules the code enforces

- **One factor per run.** Every grid entry differs from the baseline in exactly one field
  (tested). The single combined run is labelled multi-factor.
- **A change only "helped" if** its CV gain beats the baseline's fold-to-fold std
  (floor 0.005) **and** validation agrees. Otherwise: *no evidence of improvement*.
- **Selection is fixed before looking at test:** best CV macro-F1 among runs that
  helped; ties go to fewer changes. If nothing helped, the baseline stays.
- **Test is protected.** `run` never loads test rows into the experiment code
  (a test corrupts every test label and checks the logged numbers don't move).
  `final.json` is created *before* scoring, so a second call, a race or a crash mid-scoring
  all refuse to look again. Delete `reports/final.json` only to start over.
- **Reproducible:** fixed seed, config fingerprints, data hashes in every record.
  A run logged on different data or with changed settings under the same name is an error.

## Results

Full table and analysis: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

| | Test macro-F1 | Test accuracy | `outage` recall |
|---|---|---|---|
| Day 9 baseline | 0.8202 | 0.8613 | 0.444 (16/36) |
| **Selected: unigrams only** | **0.8529** | **0.8758** | **0.639 (23/36)** |

Selected by the pre-set rule: `ngram_range=(1,1)` (CV +0.051, validation +0.028). One test
measurement, no confidence interval.

## Assumptions and limitations

- Selection uses CV on train, confirmed on validation; `class_weight=balanced` had a higher
  *validation* F1 (0.884) but a lower CV score, and I did not switch rules after seeing it.
- Hyperparameters were picked from small grids on the same CV folds, so CV scores are
  slightly optimistic. Validation is the unbiased check.
- Gains from different changes do not add up (the combined run is worse than its best part).
  The pair unigrams + balanced weights was run afterwards (validation only) and is also worse than either part alone; see `docs/EXPERIMENTS.md`.
- The rare-class threshold shift did not help here. Its factor is tuned with nested CV.
- Single seed, single split, one test measurement.
- The final model is refitted on train + val (as in Day 9); its validation numbers therefore
  describe the train-only fit.
- Raised `C` means weaker regularization. scikit-learn 1.10 renamed it `alpha = 1/C`; the code passes `alpha`.
