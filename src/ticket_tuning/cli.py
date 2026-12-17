"""Command line: python -m ticket_tuning.cli {diagnose,run,compare,final}"""
import argparse
import sys

from . import runner
from .compare import to_markdown


def _print_metrics(title: str, m: dict) -> None:
    print(f"\n{title}  (n={m['rows']})")
    print(f"  macro-F1 {m['macro_f1']:.4f}   accuracy {m['accuracy']:.4f}")
    print(f"  {'class':<16}{'precision':>10}{'recall':>8}{'f1':>8}{'n':>5}")
    for label, c in m["per_class"].items():
        print(f"  {label:<16}{c['precision']:>10.3f}{c['recall']:>8.3f}{c['f1']:>8.3f}{c['support']:>5}")


def _show_diagnosis(d: dict) -> None:
    print(f"train macro-F1 {d['train_macro_f1']}   CV {d['cv_macro_f1']['mean']} "
          f"± {d['cv_macro_f1']['std']}   validation {d['val_macro_f1']}   gap {d['gap']}")
    print(f"assessment: {d['assessment']}\ncurve: {d['curve_trend']}\n\nlearning curve")
    for p in d["learning_curve"]:
        print(f"  {p['fraction']:>4.0%} ({p['rows']:>5} rows)  train {p['train_macro_f1']:.4f}  "
              f"val {p['val_macro_f1']:.4f}")
    print("\nlargest confusions (validation)")
    for c in d["top_confusions"]:
        print(f"  {c['actual']} -> {c['predicted']}: {c['count']}")


def _show_final(result: dict) -> None:
    print(f"selected: {result['selected']}  ({result['reason']})")
    _print_metrics("selected | TEST", result["test"])
    if result["baseline_test"]:
        _print_metrics("baseline | TEST", result["baseline_test"])
        print(f"\nmacro-F1 vs baseline: {result['macro_f1_delta_vs_baseline']:+.4f}")
    print(f"note: {result['caveat']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["diagnose", "run", "compare", "final"])
    parser.add_argument("--data", default="data", help="folder with tickets.csv.gz and split.json")
    parser.add_argument("--reports", default="reports", help="folder for results")
    args = parser.parse_args(argv)

    try:
        if args.command == "diagnose":
            _show_diagnosis(runner.run_diagnosis(args.data, args.reports))
        elif args.command == "run":
            runs = runner.run_experiments(args.data, args.reports)
            print(f"{len(runs)} runs logged in {args.reports}/{runner.LOG_FILE}")
        elif args.command == "compare":
            print(to_markdown(runner.run_comparison(args.reports)))
        else:
            _show_final(runner.run_final(args.data, args.reports))
    except (ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
