#!/usr/bin/env bash
# Set up (first run only), run the tests, then every stage in order.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
    if command -v uv >/dev/null; then
        uv venv -q .venv
        uv pip install -q --python .venv/bin/python -r requirements.txt
    else
        python3 -m venv .venv
        .venv/bin/pip install -q -r requirements.txt
    fi
fi

export PYTHONPATH=src
.venv/bin/pytest -q
for stage in diagnose run compare; do
    .venv/bin/python -m ticket_tuning.cli "$stage"
done

# The test set may be scored once. Delete reports/final.json only to start over.
if [ -e reports/final.json ]; then
    echo "final: test set already scored, see reports/final.json"
else
    .venv/bin/python -m ticket_tuning.cli final
fi
