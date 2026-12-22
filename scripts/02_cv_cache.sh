#!/bin/bash
# Cache of the cross-validation (parsed tables, embeddings as arrays) and the participant folds.
set -euo pipefail
: "${TBP_WORK:?source scripts/env.sh first}"
cd "$TBP_REPO/cv"
$PY cv_data.py build --initial-csv "$TBP_WORK/tables/initial_uq_dataset.csv" \
    --final-csv "$TBP_WORK/tables/FINAL_UQ_DATASET.csv" --out "$TBP_WORK/cv_cache"
# The folds of the paper are in folds/folds.json (participant ids of the UQ release). The command
#   $PY cv_data.py folds --cache "$TBP_WORK/cv_cache" --out "$TBP_WORK/cv_cache/folds.json"
# makes them from the cache (5 folds x 3 repeats, seed 2026, inner validation 20%).
cp "$TBP_REPO/folds/folds.json" "$TBP_WORK/cv_cache/folds.json"
