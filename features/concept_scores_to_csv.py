"""Write the seven concept-score columns of a table from a score file of compute_concept_scores.py.

Each row gets the scores of its image, matched by image path (with the TBP_IMAGE_ROOT prefix removed
if that variable is set, as in compute_concept_scores.py and cv/cv_data.py). Existing concept columns
are replaced; new ones are appended. Rows whose image has no score get empty values and are counted.

    python features/concept_scores_to_csv.py --table tables/multimodal_longitudinal_table.csv \
        --scores features/dermlip_scores/uq/concepts_v1__openai.npz --out tables/uq_concept_scores_all.csv

For SDDI1, a list of the images (CSV with image_path) as table gives the concept-score file that
data_prep/build_sddi1_table.py expects.
"""
import argparse
import os

import numpy as np
import pandas as pd

CONCEPTS = ["pigment network", "blue whitish veil", "vascular structures", "pigmentation", "streaks",
            "dots and globules", "regression structure"]
IMAGE_ROOT = os.environ.get("TBP_IMAGE_ROOT", "").rstrip("/")
IMAGE_ROOT = IMAGE_ROOT + "/" if IMAGE_ROOT else ""


def image_key(path: object) -> str:
    s = str(path)
    return (s.replace(IMAGE_ROOT, "") if IMAGE_ROOT else s).replace("\\", "/").strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True, help="CSV with an image-path column")
    ap.add_argument("--scores", required=True, help="concepts_v1__openai.npz (arrays keys and X)")
    ap.add_argument("--column", default="image_path")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    table = pd.read_csv(args.table, low_memory=False)
    z = np.load(args.scores, allow_pickle=True)
    if z["X"].shape[1] != len(CONCEPTS):
        raise SystemExit(f"{args.scores}: {z['X'].shape[1]} columns, expected {len(CONCEPTS)}")
    scores = pd.DataFrame(z["X"].astype(np.float64), columns=CONCEPTS, index=[image_key(k) for k in z["keys"]])
    scores = scores[~scores.index.duplicated()]
    keys = table[args.column].map(image_key)
    for c in CONCEPTS:
        table[c] = keys.map(scores[c]).to_numpy()
    missing = int(table[CONCEPTS[0]].isna().sum())
    table.to_csv(args.out, index=False)
    print(f"{args.out}: {len(table):,} rows, {len(table) - missing:,} with scores, {missing:,} without")


if __name__ == "__main__":
    main()
