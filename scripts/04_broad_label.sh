#!/bin/bash
# Sensitivity analysis with a broader positive label (any diagnosis other than benign at any visit), same
# folds, imbalance mode all_weighted, the selected model and the main comparisons. Needs 02_cv_cache.sh.
set -euo pipefail
: "${TBP_WORK:?source scripts/env.sh first}"
W=$TBP_WORK
B=$W/cv_cache_broad
mkdir -p $B $W/logs
for f in visits.pkl panderm.npy aug_visits.pkl aug_panderm.npy build_report.json; do ln -sf $W/cv_cache/$f $B/$f; done
$PY - "$W/cv_cache" "$B" <<'EOF'
import sys
import numpy as np, pandas as pd
cache, broad_cache = sys.argv[1:3]
V = pd.read_pickle(f"{cache}/visits.pkl")
L = pd.read_pickle(f"{cache}/lesions.pkl")
dx = V["Diagnosis"].astype(str).str.strip().str.lower()
broad = (dx != "benign").groupby(V["lesion_id"].astype(str)).max()
L["target_high_risk"] = L["target"]
L["target"] = L["lesion_id"].astype(str).map(broad).fillna(False).astype(np.int8)
print("broad positives", int(L.target.sum()), "participants", L.loc[L.target == 1, "participant"].nunique(),
      "high-risk positives", int(L.target_high_risk.sum()), "high-risk not broad", int(((L.target_high_risk == 1) & (L.target == 0)).sum()))
print(dx[~dx.isin(["benign"])].value_counts().to_string())
L.to_pickle(f"{broad_cache}/lesions.pkl")
EOF
cd "$TBP_REPO/cv"
E="max_pool_embeddings_only longitudinal_embeddings_only longitudinal_concepts_only longitudinal_no_metadata single_first_embeddings_only"
pids=()
for R in 0 1 2; do
  $PY run_cv.py --cache $B --folds $W/cv_cache/folds.json --out $W/cv_runs_broad --imbalance all_weighted \
     --seeds 42 123 456 --experiments $E --repeats $R > $W/logs/cv_broad_r$R.log 2>&1 &
  pids+=($!)
  sleep 3
done
rc=0
for p in "${pids[@]}"; do wait $p || rc=1; done
[ $rc -eq 0 ] || { echo "broad runs failed"; exit 1; }
$PY analyze_cv.py --cache $B --folds $W/cv_cache/folds.json --runs $W/cv_runs_broad/all_weighted__none \
  --out $W/cv_runs_broad/analysis_broad \
  --focus max_pool_embeddings_only longitudinal_embeddings_only longitudinal_concepts_only longitudinal_no_metadata single_first_embeddings_only \
  --pairs longitudinal_embeddings_only:longitudinal_concepts_only max_pool_embeddings_only:single_first_embeddings_only
