# Multi-visit TBP benchmark

Code for the paper

> I.-E. Rusu, N.-G. Barcan, F. Leon, and A. Alexandrescu, "Recognition of High-Risk Skin Lesions in
> Multi-Visit Total-Body Photography Using Foundation-Model Embeddings and Zero-Shot Concept Scores,"
> submitted to *IEEE Access*.

The code builds a multi-visit benchmark from the longitudinal total-body photography (TBP) release of the
University of Queensland (UQ) and compares single-visit and multi-visit models of high-risk lesions under
participant-level cross-validation. Each visit is described by PanDerm foundation-model embeddings, by
seven zero-shot concept scores computed with DermLIP, by clinical metadata, or by combinations of these.

## Contents

| Folder | What it holds |
|---|---|
| `data_prep/` | UQ tile table with lesion timelines, multi-visit table, augmented positives, SDDI1 table |
| `features/` | PanDerm embeddings (with a check that the checkpoint really loads), DermLIP image features and concept scores, DINOv2 reference features, unpacking of the released features |
| `cv/` | Cross-validation cache and folds, training of all neural models, learned baselines, analyses (out-of-fold AUROC, paired tests, model selection, operating points, strata), metadata permutation null, repeatability, tile sheets |
| `analysis/` | Analyses behind single tables and figures of the paper |
| `scripts/` | The pipeline as shell scripts, in order, and the paths they use (`env.example.sh`) |
| `folds/` | The participant folds used for all results (`folds.json`, `folds.csv`) |

The configuration of every experiment is in `cv/run_cv.py` (`EXPERIMENTS`, `SETS`) and
`cv/baselines_cv.py`, and the exact command lines are in `scripts/`.

## Data

The datasets are not redistributed here. Download them from their sources, under their terms:

- **UQ longitudinal TBP dataset**: N. Ghahari, L. Caffery, B. Betz-Stablein, A. Mothershaw, D. Jayasinghe,
  C. Primiero, S. S. Chandra, J. Torrano, H. P. Soyer, and M. Janda, "A longitudinal dataset of tile and
  corresponding dermoscopic images with metadata for identifying skin cancers," The University of
  Queensland, 2025, dataset, https://doi.org/10.48610/a13deaf. It is released on UQ eSpace under the terms
  "Permitted Re-use with Acknowledgement": cite this reference when you use the data or anything derived
  from it, including the released features. Descriptor: N. Ghahari et al., *Scientific Data* 12, 1602,
  2025, https://doi.org/10.1038/s41597-025-05880-2. The scripts read the `data` folder of the release
  (`Tile Images`, `Dermoscopic Images`, `Participant's Metadata.xlsx`).
- **SDDI1**, Repeated Dermoscopic Images of Melanocytic Lesions (University Hospital Basel), ISIC Archive,
  https://doi.org/10.34970/560760, CC BY-NC 4.0: `metadata.csv` and the images, for the repeatability
  analysis.
- **Derm7pt** (J. Kawahara et al., *IEEE J. Biomed. Health Inform.* 23(2), 2019): `meta/meta.csv` and
  `images/`, for the comparison of the concept scores with expert labels.

## Models

- **PanDerm** (S. Yan et al., *Nature Medicine* 31, 2025): the code of the official PanDerm repository
  (`classification/`) and the PanDerm-Large checkpoint `panderm_ll_data6_checkpoint-499.pth`,
  SHA-256 `23405e92f853c6f7ac9da80ccf4cfde84d4feb22cd9d7b98c7e850e3875554b2`. PanDerm's loader skips
  tensors it cannot match without an error, so `features/check_panderm_checkpoint.py` compares the
  encoder with the file and the extraction stops unless all encoder tensors (366 of 366) come from it.
  The embedding of an image is the class token after the final LayerNorm (1,024 values).
- **DermLIP** (Derm1M, S. Yan et al., ICCV 2025): the Derm1M repository (its open_clip code and the term
  lists of its concept annotation, `concept_annotation/term_lists/ConceptTerms.json`), the DermLIP
  checkpoint `open_clip_pytorch_model.bin` of PanDerm-base-w-PubMed-256, SHA-256
  `928111944083fc75f0f13bbdc25b9d6adda1216acda579d386a21fe1a785ac49`, and a local copy of the tokenizer
  `neuml/pubmedbert-base-embeddings`. Both towers are loaded strictly. The Derm1M code and term lists
  are licensed CC BY-NC 4.0; they are used from their repository and not copied here.
- **DINOv2** ViT-S/14 (`vit_small_patch14_dinov2.lvd142m` in timm), weights loaded strictly from a local
  safetensors file; a reference encoder without dermatology pretraining.

## Concept scores

For each of the seven concepts of the seven-point checklist (pigment network, blue-whitish veil,
vascular structures, pigmentation, streaks, dots and globules, regression structure), the score of an
image follows the concept annotation of Derm1M: for each of 6 prompt templates, the mean cosine
similarity of the image with the template filled with each term of the concept is compared with the
similarity to the template's reference prompt (softmax with temperature exp(-4.5944)), and the
probabilities are averaged over the templates. Images are normalized with the OpenAI-CLIP statistics.
`features/compute_concept_scores.py` computes these scores (`concepts_v1`), a version with corrected
"streaks" terms (`concepts_v2`), and two kinds of control prompts (random words, everyday objects).

## Environment

Python 3.12 with the packages in `requirements.txt` (PyTorch 2.10.0 with CUDA 12.8). The DermLIP steps
(`features/extract_dermlip_image_features.py`, `features/compute_concept_scores.py`) need the
`transformers` version of the Derm1M code: `requirements-dermlip.txt`, selected with `DERMLIP_PY` in
`scripts/env.sh`. All results were computed on one NVIDIA GeForce RTX 5080 (16 GB).

## Running

```bash
cp scripts/env.example.sh scripts/env.sh    # then edit the paths
source scripts/env.sh
bash scripts/01_prepare_data.sh    # tables and image features (GPU)
bash scripts/02_cv_cache.sh        # cross-validation cache and folds
bash scripts/03_cv_runs.sh         # all cross-validated runs and their analyses (GPU)
bash scripts/04_broad_label.sh     # sensitivity analysis with the broader positive label
bash scripts/05_analyses.sh        # remaining analyses, Fig. 3 and Fig. 4 (CPU)
```

Without a GPU for the image features, download the released features (see "Extracted features") and run
`bash scripts/01_prepare_data_from_release.sh /path/to/release` in place of `01_prepare_data.sh`; the
other scripts stay the same. The training in `03_cv_runs.sh` still uses a GPU.

Everything is written under `$TBP_WORK`: `tables/`, `features/`, `cv_cache/` and `cv_runs/`. In
`cv_runs/`, each configuration `<imbalance>__<cut>` has one folder per experiment with the
inner-validation and test predictions of every repeat, fold and seed, and each analysis folder holds CSV
files and a `report.md`. `cv/run_cv.py` skips finished runs, so `03_cv_runs.sh` can be restarted.

Tables and feature files are matched by image path. If the tables hold absolute paths under a data
folder while the feature files hold paths relative to it, set `TBP_IMAGE_ROOT` to that folder.

## Protocol in brief

- Multi-visit dataset: lesions with tiles from at least two timepoints, one visit per timepoint;
  66,112 lesions, 173,997 visits, 330 participants. A lesion is positive if any visit carries a high-risk
  diagnosis (melanoma, basal cell carcinoma, squamous cell carcinoma, actinic keratosis, atypical
  melanocytic proliferation): 98 positives from 62 participants.
- Five-fold cross-validation over participants, repeated three times (15 folds), stratified by
  "participant has a high-risk lesion" and cohort. In each fold, 20% of the training participants form the
  inner validation part, used for early stopping, decision thresholds and model selection; the test folds
  are used only for reporting. Three seeds per fold, averaged.
- Class imbalance: all training negatives with a weighted loss (chosen against k-means and random
  undersampling with augmented positives by the selection rule).
- Model selection: the highest mean inner-validation AUROC; every candidate within one standard error of
  it counts as tied, and the simplest tied model is chosen.
- Statistics: corrected resampled t-test (Nadeau and Bengio, 2003) on the fold differences with Holm
  adjustment, and out-of-fold AUROC with 95% intervals from 1,000 participant bootstrap resamples (the
  same resamples for every model).

## Tables and figures of the paper

| Paper | Produced by | Output under `$TBP_WORK` |
|---|---|---|
| Tables 2, 3, 8 (dataset, flow, folds) | `cv/cv_data.py build`, `cv/analyze_cv.py` | `cv_cache/build_report.json`, `cv_runs/analysis_main/split_composition.csv` |
| Tables 10, 11 (repeatability) | `cv/repeatability_icc.py` | `cv_runs/repeatability/` |
| Table 12 (class imbalance) | `cv/run_cv.py --set imbalance` | `cv_runs/analysis_imbalance/` |
| Tables 13, 14, 17 (feature configurations, paired comparisons, temporal controls) | `cv/run_cv.py --set main`, `--set extra`, `cv/baselines_cv.py` | `cv_runs/analysis_main/`, `cv_runs/analysis_final/` |
| Table 15 (matched representations) | `cv/run_cv.py --set matched`, `--set dinov2` | `cv_runs/analysis_matched/`, `cv_runs/analysis_dinov2/` |
| Table 16 (use of the concepts) | `cv/baselines_cv.py`, `cv/run_cv.py --set extra`, `analysis/coefficient_summary.py`, `analysis/derm7pt_check.py` | `cv_runs/baselines__none/coefficient_summary.csv`, `cv_runs/analysis_final/`, `cv_runs/derm7pt_check/` |
| Table 18 (cut sequences) | `cv/run_cv.py --set cut`, `cv/baselines_cv.py --cut` | `cv_runs/analysis_cut/`, `cv_runs/analysis_baselines_cut/` |
| Section IV-G and Fig. 3 (post-diagnosis visits) | `cv/positive_tile_sheets.py`, `analysis/change_scores.py`, `analysis/gain_by_change.py`, `analysis/tile_figure.py` | `cv_runs/tile_sheets/`, `cv_runs/change_scores/`, `cv_runs/gain_by_change/`, `cv_runs/tile_figure/` |
| Table 19 (early and late positives) | `analysis/late_positives.py` | `cv_runs/late_positives/` |
| Table 20 (verified negatives) | `cv/analyze_cv.py`, `analysis/examined_vs_default.py` | `cv_runs/analysis_main/`, `cv_runs/examined_vs_default/` |
| Table 21 (architectures, learned baselines) | `cv/run_cv.py --set main`, `cv/baselines_cv.py` | `cv_runs/analysis_final/` |
| Table 22 and Fig. 4 (selected model) | `cv/analyze_cv.py`, `analysis/oof_curves.py`, `analysis/auprc_check.py` | `cv_runs/analysis_main/`, `cv_runs/oof_curves/` |
| Broader positive label | `scripts/04_broad_label.sh` | `cv_runs_broad/analysis_broad/` |
| Metadata permutation null | `cv/metadata_null_cv.py` | `cv_runs/metadata_null/` |
| Encoders by cohort | `analysis/cohort_overlap.py` | `cv_runs/cohort_overlap/` |

## Folds

`folds/folds.json` is the fold file of all results: for each repeat and fold, the participant ids of the
UQ release in the training, inner-validation and test parts. `folds/folds.csv` holds the same as one row
per participant, repeat and fold. `scripts/02_cv_cache.sh` copies `folds.json` into the cache;
`python cv/cv_data.py folds` makes the folds from the cache (seed 2026).

## Extracted features

The image features of the UQ tiles and SDDI1 images used for the results are the files of release
[v1.0](https://github.com/h23ro/multivisit-tbp-benchmark/releases/tag/v1.0) (1.34 GB in all):

| File | Size | Content |
|---|---|---|
| `panderm_uq.npz` | 669 MB | PanDerm embeddings of the 174,104 UQ tiles of lesions imaged at two or more timepoints |
| `panderm_uq_aug.npz` | 9.8 MB | PanDerm embeddings of the 2,560 augmented tiles of the high-risk lesions |
| `panderm_sddi1.npz` | 2.2 MB | PanDerm embeddings of the 585 SDDI1 images |
| `dermlip_uq.npz`, `dermlip_uq_aug.npz`, `dermlip_sddi1.npz` | 392, 5.7, 1.3 MB | DermLIP concept scores, control prompt scores and image embeddings of the same images |
| `dinov2_uq.npz`, `dinov2_uq_aug.npz` | 255, 3.7 MB | DINOv2 features of the UQ and augmented tiles |
| `release_info.json`, `SHA256SUMS` | | Description of the arrays, checksums |

Each file holds `keys`, the image paths relative to the dataset (UQ tiles from `Tile Images/` on,
augmented tiles and SDDI1 images by file name), and arrays with one row per key; all files of a dataset
list the same images in the same order. `X` holds the PanDerm embeddings (float32, 1,024 values) or the
DINOv2 features (384 values). The DermLIP files hold `concepts_v1` (the seven concept scores of the
paper's tables, float64), `concepts_v2` (corrected "streaks" terms), `prompts_random_0` to `_4` and
`prompts_nonderm_0` to `_4` (control prompts), each with the seven columns in the order of "Concept
scores", and `dermlip_embedding` (512 values). For the UQ and augmented tiles, `concepts_v1` holds the
values of the cross-validation input tables, which `features/compute_concept_scores.py` reproduces to
within 6e-6. The 32 tiles that the UQ table lists but the UQ release lacks have no features.

To use them, download the files into one folder, for example with
`gh release download v1.0 --repo h23ro/multivisit-tbp-benchmark --dir release`, and run
`bash scripts/01_prepare_data_from_release.sh release` in place of `01_prepare_data.sh`. The script checks
the files against `SHA256SUMS`, builds the tables from the UQ and SDDI1 releases, and writes, with
`features/unpack_release.py`, the feature files that the GPU steps of `01_prepare_data.sh` write, under
your own image paths. The cross-validation cache built from them by `02_cv_cache.sh`, and every feature
group the runs read, are identical to those behind the results of the paper. Derm7pt is not in the
release, because its images are distributed under their own
terms: `analysis/derm7pt_check.py` needs its scores from steps 6 and 7 of `01_prepare_data.sh`, and
`05_analyses.sh` skips it without them.

The features are derived from the UQ dataset and SDDI1 and were computed with PanDerm (CC BY-NC-ND 4.0)
and DermLIP (CC BY-NC 4.0). They are released under CC BY-NC 4.0, for non-commercial research. If you
use them, please cite the paper, the UQ dataset (see "Data") and the models.

## Notes

- Training on the GPU is not bit-for-bit deterministic, so reruns give slightly different values.
- Lesions are linked across visits by the release's "Corresponding_LesionID_for_next_*" columns
  (`data_prep/build_uq_table.py`); the 144 tiles that the table lists twice (the merge with the
  embeddings in `data_prep/build_final_uq_dataset.py` repeats them further) and the 32 tiles missing in
  the release are removed when the cache is built.

## License

The code in this repository is released under the Apache License 2.0 (`LICENSE`). The feature files
of the release are released under CC BY-NC 4.0 (see "Extracted features"). The datasets, model weights
and third-party code it uses keep their own licences.

## Citation

If you use this code or the released features, please cite the paper above (the full reference will be
added on publication) and the UQ dataset (see "Data").
