#!/bin/bash
# Tables and image features, from the dataset releases to the two input tables of the cross-validation.
# Needs a GPU for the feature extraction. Run from anywhere after: source scripts/env.sh
set -euo pipefail
: "${TBP_WORK:?source scripts/env.sh first}"
R=$TBP_REPO
DERMLIP_PY=${DERMLIP_PY:-$PY}
cd "$TBP_WORK"
mkdir -p tables features/uq features/uq_aug features/sddi1 features/derm7pt features/dinov2/uq_all

# 1. Tile table of the UQ release (one row per tile, lesion timelines, metadata, dermoscopy links)
$PY $R/data_prep/build_uq_table.py --data-dir "$UQ_DATA" --out-dir tables

# 2. PanDerm embeddings of the tiles of the lesions imaged at two or more timepoints
$PY $R/features/extract_panderm_embeddings.py --list tables/multimodal_longitudinal_table_v2.csv \
    --out features/uq/panderm_embeddings.csv

# 3. DermLIP image features and concept scores of the same tiles (prompts of Derm1M's concept annotation)
dermlip() {  # name list
  $DERMLIP_PY $R/features/extract_dermlip_image_features.py --list "$2" --column image_path --root . \
      --out-dir features/dermlip/$1 --checkpoint "$DERMLIP_CHECKPOINT" --derm1m-root "$DERM1M_ROOT" \
      --batch-size 256 --num-workers 8
}
scores() {  # NAME=folder ...
  $DERMLIP_PY $R/features/compute_concept_scores.py --derm1m-root "$DERM1M_ROOT" --checkpoint "$DERMLIP_CHECKPOINT" \
      --hf-dir "$PUBMEDBERT_DIR" --terms "$DERM1M_ROOT/concept_annotation/term_lists/ConceptTerms.json" \
      --out features/dermlip_scores "$@"
}
dermlip uq tables/multimodal_longitudinal_table_v2.csv
scores --features uq=features/dermlip/uq

# 4. Multi-visit table: concept-score columns, PanDerm embeddings, rows without an image dropped
$PY $R/features/concept_scores_to_csv.py --table tables/multimodal_longitudinal_table_v2.csv \
    --scores features/dermlip_scores/uq/concepts_v1__openai.npz --out tables/uq_concept_scores_all.csv
$PY $R/data_prep/build_final_uq_dataset.py --concepts tables/uq_concept_scores_all.csv \
    --embeddings features/uq/panderm_embeddings.csv --out tables/final_uq_dataset.csv
$PY $R/data_prep/replace_embeddings.py --table tables/final_uq_dataset.csv \
    --vectors features/uq/panderm_embeddings.csv --out tables/initial_uq_dataset.csv

# 5. Augmented positives (used only by the imbalance modes kmeans_aug and random_aug)
$PY $R/data_prep/kmeans_negatives.py --input tables/final_uq_dataset.csv --output_dir tables/uq_balanced
$PY $R/data_prep/augment_positives.py --input tables/uq_balanced/balanced_sample_1.csv \
    --output_csv tables/uq_balanced/uq_balanced_final.csv --output_img_dir data/uq_aug
$PY $R/data_prep/clean_dataset.py --input tables/uq_balanced/uq_balanced_final.csv \
    --output tables/uq_balanced/final_uq_dataset_clean.csv
$PY $R/data_prep/list_augmented_images.py --table tables/uq_balanced/final_uq_dataset_clean.csv \
    --out features/uq_aug/augmented_images.csv
$PY $R/features/extract_panderm_embeddings.py --list features/uq_aug/augmented_images.csv \
    --out features/uq_aug/panderm_embeddings_augmented.csv
dermlip uq_aug features/uq_aug/augmented_images.csv

# 6. SDDI1 (repeatability) and Derm7pt (expert labels): PanDerm and DermLIP features
$PY $R/features/extract_panderm_folder.py --image-dir "$SDDI1_DIR/images" --out features/sddi1/embeddings_sddi1.csv
$PY -c "import sys, pandas as pd; pd.read_csv(sys.argv[1], usecols=['image_path']).to_csv(sys.argv[2], index=False)" \
    features/sddi1/embeddings_sddi1.csv features/sddi1/images_sddi1.csv
dermlip sddi1 features/sddi1/images_sddi1.csv
$PY - "$DERM7PT_META" "$DERM7PT_DIR/images" features/derm7pt/images_derm7pt.csv <<'EOF'
import sys, pandas as pd
meta, images, out = sys.argv[1:4]
m = pd.read_csv(meta)
paths = pd.concat([m["derm"], m["clinic"]]).astype(str).map(lambda p: f"{images}/{p}").drop_duplicates()
pd.DataFrame({"image_path": paths}).to_csv(out, index=False)
print(len(paths), "Derm7pt images listed")
EOF
dermlip derm7pt features/derm7pt/images_derm7pt.csv

# 7. All concept and prompt scores (v1, v2, control prompts) and DermLIP embeddings; uq_all = uq + uq_aug
scores --features uq=features/dermlip/uq uq_aug=features/dermlip/uq_aug sddi1=features/dermlip/sddi1 \
    derm7pt=features/dermlip/derm7pt --combine uq_all=uq,uq_aug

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

# 10. DINOv2 reference features of the original and augmented tiles
$PY $R/features/extract_dinov2_features.py --lists tables/multimodal_longitudinal_table_v2.csv \
    features/uq_aug/augmented_images.csv --root . --weights "$DINOV2_WEIGHTS" \
    --out features/dinov2/uq_all/dinov2_embedding.npz --batch-size 128 --num-workers 8

echo "[$(date)] data preparation done"
