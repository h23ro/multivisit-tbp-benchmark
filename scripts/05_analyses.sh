#!/bin/bash
# Analyses that read the cache and the finished runs (CPU). Needs 03_cv_runs.sh.
set -euo pipefail
: "${TBP_WORK:?source scripts/env.sh first}"
W=$TBP_WORK
S=$W/features/dermlip_scores
cd "$TBP_REPO"
A="--cache $W/cv_cache --folds $W/cv_cache/folds.json"

# Repeatability of the representations (SDDI1 and UQ negatives), Tables 10 and 11
$PY cv/repeatability_icc.py --sddi1-table $W/tables/final_sddi1.csv --sddi1-panderm $W/features/sddi1/embeddings_sddi1.csv \
    --sddi1-scores $S/sddi1 --uq-scores $S/uq_all --cache $W/cv_cache --out $W/cv_runs/repeatability
# Permutation null of the metadata-only models
$PY cv/metadata_null_cv.py $A --out $W/cv_runs/metadata_null
# Logistic-regression coefficients of the concept models (Table 16) and agreement with Derm7pt expert labels
$PY analysis/coefficient_summary.py
if [ -f "$S/derm7pt/concepts_v1__openai.npz" ]; then
  $PY analysis/derm7pt_check.py
else  # not in the feature release: compute the Derm7pt scores with steps 6 and 7 of 01_prepare_data.sh
  echo "skipped analysis/derm7pt_check.py: no Derm7pt scores in $S/derm7pt"
fi
# Post-diagnosis visits: tile sheets, change between visits, gain without the most changed positives (Section IV-G)
$PY cv/positive_tile_sheets.py --cache $W/cv_cache --out $W/cv_runs/tile_sheets
$PY analysis/change_scores.py
$PY cv/positive_tile_sheets.py --cache $W/cv_cache --out $W/cv_runs/tile_sheets/most_changed \
    --lesions-csv $W/cv_runs/change_scores/positive_change_scores.csv --top 20
$PY analysis/gain_by_change.py
$PY analysis/tile_figure.py                 # Fig. 3
# Positives high-risk from the first visit or later (Table 19); examined vs default-label negatives (Table 20)
$PY analysis/late_positives.py
$PY analysis/examined_vs_default.py
# Encoders by cohort (pretraining overlap)
$PY analysis/cohort_overlap.py
# Selected model: out-of-fold ROC and PR curves (Fig. 4) and the pooled vs per-fold AUPRC
$PY analysis/oof_curves.py
$PY analysis/auprc_check.py
