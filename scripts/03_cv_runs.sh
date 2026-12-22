#!/bin/bash
# All cross-validated runs and their analyses, in the order of the paper. GPU for run_cv.py, CPU for the rest.
# Every run_cv.py set runs as three processes, one per CV repeat (one process alone keeps the GPU busy
# only part of the time). Finished runs are skipped, so the script can be restarted after an interruption.
# Usage: source scripts/env.sh; bash scripts/03_cv_runs.sh
set -euo pipefail
: "${TBP_WORK:?source scripts/env.sh first}"
W=$TBP_WORK
S=$W/features/dermlip_scores/uq_all     # DermLIP embeddings and prompt scores (OpenAI-CLIP normalization)
D=$W/features/dinov2/uq_all/dinov2_embedding.npz
cd "$TBP_REPO/cv"
mkdir -p "$W/logs" "$W/cv_runs"
A="--cache $W/cv_cache --folds $W/cv_cache/folds.json"
F="--features dermlip=$S/dermlip_embedding__openai.npz concepts_v2=$S/concepts_v2__openai.npz"
for i in 0 1 2 3 4; do
  F="$F prompts_random_$i=$S/prompts_random_${i}__openai.npz prompts_nonderm_$i=$S/prompts_nonderm_${i}__openai.npz"
done
MATCHED_ONLY="dermlip|pca[0-9]|concepts_v2|concepts_logit|emb_concepts_logit|prompts_"

par() {  # par LABEL IMBALANCE run_cv.py-arguments...: one process per repeat; fails if any of them fails
  local label=$1 mode=$2; shift 2
  local pids=() rc=0
  for R in 0 1 2; do
    $PY run_cv.py $A --out $W/cv_runs --imbalance $mode --seeds 42 123 456 "$@" --repeats $R \
        > $W/logs/cv_${label}_r$R.log 2>&1 &
    pids+=($!)
    sleep 3  # run_config files are named by the second
  done
  for p in "${pids[@]}"; do wait $p || rc=1; done
  return $rc
}

# Imbalance handling: the three modes on 7 shared configurations; the selection rule chose all_weighted
for MODE in kmeans_aug random_aug all_weighted; do
  echo "[$(date)] imbalance $MODE"; par imbalance_$MODE $MODE --set imbalance
done
$PY analyze_cv.py $A --runs $W/cv_runs/kmeans_aug__none $W/cv_runs/random_aug__none $W/cv_runs/all_weighted__none \
    --out $W/cv_runs/analysis_imbalance
MODE=all_weighted
N=${MODE}__none; B=baselines__none

# Main set: representations, single vs multi-visit, pooling, visit order, architectures, metadata
echo "[$(date)] main"; par main $MODE --set main
$PY analyze_cv.py $A --runs $W/cv_runs/$N --exclude "$MATCHED_ONLY" --out $W/cv_runs/analysis_main

# Cuts: sequences ending at the first high-risk visit, or at the last dermoscopy-linked visit
for CUT in first_high_risk last_dermoscopy; do
  echo "[$(date)] cut $CUT"; par cut_$CUT $MODE --set cut --cut $CUT
done
PAIRS=""
for X in single_first_emb_concepts single_last_emb_concepts longitudinal_no_metadata longitudinal_embeddings_only \
         longitudinal_concepts_only max_pool_emb_concepts gru_shuffle_order_emb_concepts longitudinal_full; do
  for CUT in first_high_risk last_dermoscopy; do PAIRS="$PAIRS ${MODE}__${CUT}/$X:$N/$X"; done
done
$PY analyze_cv.py $A --runs $W/cv_runs/$N $W/cv_runs/${MODE}__first_high_risk $W/cv_runs/${MODE}__last_dermoscopy \
    --exclude "$MATCHED_ONLY" --extra-pairs $PAIRS --out $W/cv_runs/analysis_cut

# Matched representations: DermLIP embedding, PCA, logit and corrected concept scores, control prompts
echo "[$(date)] matched"; par matched $MODE --set matched $F
$PY analyze_cv.py $A --runs $W/cv_runs/$N --out $W/cv_runs/analysis_matched \
    --focus longitudinal_embeddings_only longitudinal_concepts_only longitudinal_dermlip_only longitudinal_pca7_panderm \
            longitudinal_pca7_dermlip longitudinal_concepts_v2_only longitudinal_concepts_logit_only

# Learned baselines (CPU): logistic regression and gradient boosting on per-lesion summaries, three cuts
for CUT in none first_high_risk last_dermoscopy; do
  echo "[$(date)] baselines $CUT"
  OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 \
    $PY baselines_cv.py $A --out $W/cv_runs --cut $CUT > $W/logs/cv_baselines_$CUT.log 2>&1
done

# Extra set: pre-last models and the concept-wise ablation of the concept GRU; then the joint analysis
echo "[$(date)] extra"; par extra $MODE --set extra
$PY analyze_cv.py $A --runs $W/cv_runs/$N $W/cv_runs/$B --exclude "$MATCHED_ONLY" --out $W/cv_runs/analysis_final \
  --extra-pairs $N/longitudinal_pre_last_emb_concepts:$N/longitudinal_no_metadata \
                $N/max_pool_pre_last_emb_concepts:$N/max_pool_emb_concepts \
                $N/max_pool_emb_concepts:$N/single_first_emb_concepts \
                $N/max_pool_embeddings_only:$N/max_pool_concepts_only \
                $N/longitudinal_metadata_location:$N/longitudinal_metadata_participant \
                $B/lr_max_emb_concepts:$N/max_pool_emb_concepts $B/lr_max_emb_concepts:$N/longitudinal_no_metadata \
                $B/lr_mean_emb_concepts:$N/longitudinal_no_metadata $B/lr_max_emb_concepts:$B/lr_mean_emb_concepts \
                $B/lr_max_embeddings_only:$B/lr_concepts_summary $B/lr_mean_embeddings_only:$B/lr_mean_concepts \
                $B/lr_mean_concepts:$N/longitudinal_concepts_only $B/lr_concepts_summary:$N/longitudinal_concepts_only \
                $B/gbm_concepts_summary:$B/lr_concepts_summary $B/lr_max_emb_concepts:$B/lr_first_emb_concepts \
                $(for i in 0 1 2 3 4 5 6; do echo "$N/longitudinal_concepts_only:$N/longitudinal_concepts_drop$i"; done)
PAIRS=""
for X in lr_max_emb_concepts lr_first_emb_concepts lr_mean_emb_concepts lr_concepts_summary lr_mean_concepts; do
  for CUT in first_high_risk last_dermoscopy; do PAIRS="$PAIRS baselines__${CUT}/$X:$B/$X"; done
done
$PY analyze_cv.py $A --runs $W/cv_runs/$B $W/cv_runs/baselines__first_high_risk $W/cv_runs/baselines__last_dermoscopy \
    --extra-pairs $PAIRS --out $W/cv_runs/analysis_baselines_cut

# DINOv2 reference encoder (no dermatology pretraining) against PanDerm, DermLIP and the concept scores
echo "[$(date)] dinov2"; par dinov2 $MODE --set dinov2 --features dinov2=$D
KEEP="^(?!(longitudinal_embeddings_only|max_pool_embeddings_only|single_first_embeddings_only|longitudinal_dermlip_only|single_first_dermlip_only|longitudinal_concepts_only|max_pool_concepts_only|single_first_concepts|longitudinal_dinov2_only|max_pool_dinov2_only|single_first_dinov2_only)$)"
$PY analyze_cv.py $A --runs $W/cv_runs/$N --exclude "$KEEP" --out $W/cv_runs/analysis_dinov2 \
  --focus longitudinal_embeddings_only longitudinal_dermlip_only longitudinal_dinov2_only longitudinal_concepts_only \
          max_pool_embeddings_only max_pool_dinov2_only \
  --pairs longitudinal_embeddings_only:longitudinal_dinov2_only longitudinal_dermlip_only:longitudinal_dinov2_only \
          longitudinal_dinov2_only:longitudinal_concepts_only max_pool_embeddings_only:max_pool_dinov2_only \
          single_first_embeddings_only:single_first_dinov2_only max_pool_dinov2_only:max_pool_concepts_only
echo "[$(date)] all runs and analyses done"
