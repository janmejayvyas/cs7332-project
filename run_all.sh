#!/usr/bin/env bash
# Run every analysis, then the notebooks and the tests, inside the activated cs7332 environment.
# Finished units of work are cached in data/cache/, so an interrupted run resumes; delete
# data/cache/ for a run from scratch.
set -euo pipefail
cd "$(dirname "$0")"

for script in download_data replication simulations robustness stability tie_strength graph_learning claims figures; do
    echo "$(date -u +%H:%M:%S) $script"
    python scripts/$script.py
done
for nb in notebooks/*.ipynb; do
    echo "$(date -u +%H:%M:%S) $nb"
    python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=cs7332 "$nb"
done
python -m pytest -q
echo "$(date -u +%H:%M:%S) done"
