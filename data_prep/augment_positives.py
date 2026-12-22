# -*- coding: utf-8 -*-
"""
Image augmentation of the positive lesions (minority class).
Each augmentation makes a "new lesion" with a derived lesion_id that keeps all visits of the original lesion.

Output per positive lesion:
  LESION_000574            -> the original visits (unchanged)
  LESION_000574__flip_h    -> all visits, horizontal flip
  LESION_000574__rot90     -> all visits, rotation by 90 degrees
  LESION_000574__rot180    -> all visits, rotation by 180 degrees
  LESION_000574__rot270    -> all visits, rotation by 270 degrees
  LESION_000574__translate -> all visits, translation

The embeddings and concept scores of the new tiles are left empty here. They are computed from the
augmented images (features/) and filled in with data_prep/replace_embeddings.py and
features/concept_scores_to_csv.py. The augmented positives are used for training only, and only by the
imbalance modes kmeans_aug and random_aug of cv/run_cv.py.
"""

import argparse
import os
import numpy as np
import pandas as pd
from PIL import Image

TARGET_COL     = "Diagnosis"
LESION_ID_COL  = "lesion_id"
IMAGE_PATH_COL = "image_path"
EMBEDDING_COL  = "embedding"
CONCEPT_COLS   = [
    "pigment network", "blue whitish veil", "vascular structures",
    "pigmentation", "streaks", "dots and globules", "regression structure"
]

AUGMENTATIONS = [
    ("flip_h",    lambda img: img.transpose(Image.FLIP_LEFT_RIGHT)),
    ("rot90",     lambda img: img.rotate(90,  expand=True)),
    ("rot180",    lambda img: img.rotate(180, expand=True)),
    ("rot270",    lambda img: img.rotate(270, expand=True)),
    ("translate", lambda img: img.transform(
        img.size, Image.AFFINE,
        (1, 0, int(img.width * 0.1), 0, 1, int(img.height * 0.1))
    )),
]

# Apply the transform and save the image. Returns the new path, or None
def augment_image(orig_path, aug_name, aug_fn, aug_dir):
    if not os.path.isfile(orig_path):
        return None
    basename = os.path.basename(orig_path)
    name, ext = os.path.splitext(basename)
    new_filename = f"{name}__{aug_name}{ext}"
    new_path = os.path.join(aug_dir, new_filename)
    try:
        img = Image.open(orig_path).convert("RGB")
        aug_fn(img).save(new_path)
        return new_path
    except Exception as e:
        print(f"  ERROR for {orig_path}: {e}")
        return None


#     Augment all visits of a lesion with the same transform.
#     Returns a new DataFrame with the derived lesion_id and the new image_path.
def augment_lesion_group(df_lesion, aug_name, aug_fn, aug_dir):
    new_rows = []
    new_lesion_id = f"{df_lesion[LESION_ID_COL].iloc[0]}__{aug_name}"

    for _, row in df_lesion.iterrows():
        new_path = augment_image(row[IMAGE_PATH_COL], aug_name, aug_fn, aug_dir)
        if new_path is None:
            continue
        new_row = row.copy()
        new_row[LESION_ID_COL]  = new_lesion_id
        new_row[IMAGE_PATH_COL] = new_path
        new_row[EMBEDDING_COL]  = np.nan
        for col in CONCEPT_COLS:
            if col in new_row.index:
                new_row[col] = np.nan
        new_rows.append(new_row)

    if not new_rows:
        return None
    return pd.DataFrame(new_rows, columns=df_lesion.columns)


def main(input_csv, output_csv, output_img_dir):
    aug_dir = os.path.join(output_img_dir, "augmented")
    os.makedirs(aug_dir, exist_ok=True)

    print(f"\n[1/3] Loading dataset: {input_csv}")
    df = pd.read_csv(input_csv, low_memory=False, encoding="latin-1")

    # all visits of the positive lesions
    malign_lesion_ids = set(df[df[TARGET_COL] != "benign"][LESION_ID_COL].unique())
    df_malign = df[df[LESION_ID_COL].isin(malign_lesion_ids)].copy()
    df_benign = df[~df[LESION_ID_COL].isin(malign_lesion_ids)].copy()

    n_malign_les = len(malign_lesion_ids)
    print(f"  Positive lesions: {n_malign_les} ({len(df_malign)} rows)")
    print(f"  Benign rows: {len(df_benign)}")
    print(f"  Augmentations per lesion: {len(AUGMENTATIONS)}")
    print(f"  Expected augmented lesions: {n_malign_les * len(AUGMENTATIONS)}")
    print(f"  Output image folder: {aug_dir}")

    print(f"\n[2/3] Augmenting each lesion...")
    augmented_dfs = []
    errors = 0

    lesion_groups = df_malign.groupby(LESION_ID_COL)
    for i, (lesion_id, df_lesion) in enumerate(lesion_groups):
        if i % 20 == 0:
            print(f"  Lesion {i}/{n_malign_les}...", end="\r")
        for aug_name, aug_fn in AUGMENTATIONS:
            aug_df = augment_lesion_group(df_lesion, aug_name, aug_fn, aug_dir)
            if aug_df is not None:
                augmented_dfs.append(aug_df)
            else:
                errors += 1

    print(f"\n  Augmented lesions made: {len(augmented_dfs)}")
    if errors:
        print(f"  Failed augmentations (missing images): {errors}")

    print(f"\n[3/3] Building and saving the final table: {output_csv}")
    all_parts = [df] + augmented_dfs
    df_final = pd.concat(all_parts, ignore_index=True)

    # sort by lesion_id, then timepoint
    df_final = df_final.sort_values(
        by=[LESION_ID_COL, "timepoint"],
        ascending=[True, True]
    ).reset_index(drop=True)

    n_mal_les_final = df_final[df_final[TARGET_COL] != "benign"][LESION_ID_COL].nunique()
    n_ben_les_final = df_final[df_final[TARGET_COL] == "benign"][LESION_ID_COL].nunique()
    n_mal_rows = (df_final[TARGET_COL] != "benign").sum()
    n_ben_rows = (df_final[TARGET_COL] == "benign").sum()

    print(f"  Total rows: {len(df_final)}")
    print(f"  Positive lesions (original + augmented): {n_mal_les_final}")
    print(f"  Benign lesions: {n_ben_les_final}")
    print(f"  Positive rows: {n_mal_rows}")
    print(f"  Benign rows: {n_ben_rows}")
    print(f"  Positive rate (lesions): {n_mal_les_final/(n_mal_les_final+n_ben_les_final):.4%}")
    print(f"  Positive rate (rows): {n_mal_rows/len(df_final):.4%}")

    df_final.to_csv(output_csv, index=False)
    print(f"  Saved: {output_csv}")
    print("\nDone!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Augment the positive lesions as new lesions")
    parser.add_argument("--input", required=True, help="input table (balanced_sample_1.csv from kmeans_negatives.py)")
    parser.add_argument("--output_csv", required=True, help="output table with the augmented lesions")
    parser.add_argument("--output_img_dir", required=True,
                        help="folder in which augmented/ is created")
    args = parser.parse_args()

    main(args.input, args.output_csv, args.output_img_dir)