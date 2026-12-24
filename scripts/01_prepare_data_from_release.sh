#!/bin/bash
# Same tables and feature files as 01_prepare_data.sh, but the image features come from the files of the GitHub
# release (README, "Extracted features") instead of the GPU steps 2, 3, 6, 7 and 10. The dataset releases are
# still needed: the UQ release for the tables and the augmented tiles, SDDI1 for its metadata. Derm7pt is not in
# the feature release; analysis/derm7pt_check.py needs its scores from 01_prepare_data.sh (steps 6 and 7).
# Usage: source scripts/env.sh; bash scripts/01_prepare_data_from_release.sh /path/to/release_files
set -euo pipefail
: "${TBP_WORK:?source scripts/env.sh first}"
REL=$(cd "${1:?usage: bash scripts/01_prepare_data_from_release.sh RELEASE_DIR}" && pwd)
R=$TBP_REPO
U="$PY $R/features/unpack_release.py"
cd "$TBP_WORK"
mkdir -p tables features/uq features/uq_aug features/sddi1

# 0. Checksums of the downloaded files
$U check --release "$REL"

# 1. Tile table of the UQ release (one row per tile, lesion timelines, metadata, dermoscopy links)
$PY $R/data_prep/build_uq_table.py --data-dir "$UQ_DATA" --out-dir tables

# 2-3. PanDerm embeddings, DermLIP scores and embeddings of the tiles, from the release
$U uq --release "$REL" --table tables/multimodal_longitudinal_table_v2.csv --out features

# 4. Multi-visit table: concept-score columns, PanDerm embeddings, rows without an image dropped
$PY $R/features/concept_scores_to_csv.py --table tables/multimodal_longitudinal_table_v2.csv \
    --scores features/dermlip_scores/uq/concepts_v1__openai.npz --out tables/uq_concept_scores_all.csv
$PY $R/data_prep/build_final_uq_dataset.py --concepts tables/uq_concept_scores_all.csv \
    --embeddings features/uq/panderm_embeddings.csv --out tables/final_uq_dataset.csv
$PY $R/data_prep/replace_embeddings.py --table tables/final_uq_dataset.csv \
    --vectors features/uq/panderm_embeddings.csv --out tables/initial_uq_dataset.csv

# 5. Augmented positives (used only by the imbalance modes kmeans_aug and random_aug); their features from the release
$PY $R/data_prep/kmeans_negatives.py --input tables/final_uq_dataset.csv --output_dir tables/uq_balanced
$PY $R/data_prep/augment_positives.py --input tables/uq_balanced/balanced_sample_1.csv \
    --output_csv tables/uq_balanced/uq_balanced_final.csv --output_img_dir data/uq_aug
$PY $R/data_prep/clean_dataset.py --input tables/uq_balanced/uq_balanced_final.csv \
    --output tables/uq_balanced/final_uq_dataset_clean.csv
$PY $R/data_prep/list_augmented_images.py --table tables/uq_balanced/final_uq_dataset_clean.csv \
    --out features/uq_aug/augmented_images.csv
$U aug --release "$REL" --table tables/multimodal_longitudinal_table_v2.csv \
    --list features/uq_aug/augmented_images.csv --out features

# 6-7, 10. SDDI1 features (the UQ scores of steps 7 and 10 were written by the two commands above)
$U sddi1 --release "$REL" --images "$SDDI1_DIR/images" --out features

# 8. Augmented table with the scores and embeddings of its images
$PY $R/features/concept_scores_to_csv.py --table tables/uq_balanced/final_uq_dataset_clean.csv \
    --scores features/dermlip_scores/uq_all/concepts_v1__openai.npz --out tables/uq_balanced/final_uq_dataset_scored.csv
$PY $R/data_prep/replace_embeddings.py --table tables/uq_balanced/final_uq_dataset_scored.csv \
    --vectors features/uq/panderm_embeddings.csv features/uq_aug/panderm_embeddings_augmented.csv \
    --out tables/FINAL_UQ_DATASET.csv

# 9. SDDI1 table (lesion of every image) for the repeatability analysis
$PY $R/features/concept_scores_to_csv.py --table features/sddi1/images_sddi1.csv \
    --scores features/dermlip_scores/sddi1/concepts_v1__openai.npz --out features/sddi1/sddi1_concept_scores.csv
$PY $R/data_prep/build_sddi1_table.py --metadata "$SDDI1_DIR/metadata.csv" \
    --concepts features/sddi1/sddi1_concept_scores.csv --embeddings features/sddi1/embeddings_sddi1.csv \
    --out tables/final_sddi1.csv

echo "[$(date)] data preparation from the release done"
