# Paths used by the scripts in this folder. Copy to scripts/env.sh, edit, then: source scripts/env.sh
# Every other script reads these variables; nothing else in the repository holds a machine path.

export TBP_REPO=/path/to/multivisit-tbp-benchmark   # this repository
export TBP_WORK=/path/to/work                       # working folder: tables/, features/, cv_cache/, cv_runs/
export PY="python -B"                               # Python of the environment of requirements.txt
export DERMLIP_PY="python -B"                       # Python of requirements-dermlip.txt (DermLIP steps)

# Datasets (see README, "Data")
export UQ_DATA=$TBP_WORK/data/uq/data               # the "data" folder of the UQ release
export SDDI1_DIR=$TBP_WORK/data/sddi1               # metadata.csv and images/
export DERM7PT_DIR=$TBP_WORK/data/derm7pt           # meta/meta.csv and images/
export DERM7PT_META=$DERM7PT_DIR/meta/meta.csv

# Models (see README, "Models")
export PANDERM_CODE=$TBP_WORK/PanDerm/classification                        # official PanDerm repository
export PANDERM_CHECKPOINT=$TBP_WORK/checkpoint/panderm_ll_data6_checkpoint-499.pth
export DERM1M_ROOT=$TBP_WORK/Derm1M                                         # Derm1M repository (DermLIP code)
export DERMLIP_CHECKPOINT=$TBP_WORK/checkpoint/open_clip_pytorch_model.bin  # DermLIP PanDerm-base-w-PubMed-256
export PUBMEDBERT_DIR=$TBP_WORK/hf/pubmedbert-base-embeddings               # neuml/pubmedbert-base-embeddings
export DINOV2_WEIGHTS=$TBP_WORK/hf/dinov2_vits14_lvd142m/model.safetensors  # timm vit_small_patch14_dinov2.lvd142m

# Optional: if the tables hold absolute image paths under this folder while the feature files hold
# paths relative to it, the prefix is removed before images are matched. Leave empty otherwise.
export TBP_IMAGE_ROOT=
