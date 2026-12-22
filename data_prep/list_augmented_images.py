"""List the augmented images of a table (lesion ids with a "__<transform>" suffix) for feature extraction.

    python data_prep/list_augmented_images.py --table tables/uq_balanced/final_uq_dataset_clean.csv \
        --out features/uq_aug/augmented_images.csv

The TBP_IMAGE_ROOT prefix, if set, is removed from the paths, as in the other scripts.
"""
import argparse
import os

import pandas as pd

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--table", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

R = os.environ.get("TBP_IMAGE_ROOT", "").rstrip("/")
final = pd.read_csv(args.table, usecols=["lesion_id", "image_path"])
augmented = final[final["lesion_id"].astype(str).str.contains("__")]
paths = augmented["image_path"].astype(str)
if R:
    paths = paths.str.replace(R + "/", "", regex=False)
paths = paths.str.strip().drop_duplicates()
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
pd.DataFrame({"image_path": paths}).to_csv(args.out, index=False)
print(f"{len(paths)} augmented images listed in {args.out}")
