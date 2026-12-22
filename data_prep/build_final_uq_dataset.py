"""Multi-visit UQ table: lesions with tiles from at least two timepoints, with their PanDerm embeddings.

Inputs: the tile table with the seven concept-score columns (one row per tile, from
features/concept_scores_to_csv.py) and the PanDerm embeddings of the tiles (CSV with image_path and
embedding, from features/extract_panderm_embeddings.py). Output: the rows of the lesions that have tiles
from at least two distinct timepoints, with an 'embedding' column matched by image path.

If the table holds absolute image paths and the embedding file paths relative to a data folder, set
TBP_IMAGE_ROOT to that folder: it is removed from the table's paths before they are matched.
"""
import argparse
import os

import pandas as pd

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--concepts", required=True, help="tile table with the concept-score columns (CSV)")
parser.add_argument("--embeddings", required=True, help="PanDerm embeddings (CSV with image_path and embedding)")
parser.add_argument("--out", required=True, help="output CSV (final_uq_dataset.csv)")
args = parser.parse_args()

final_table = pd.read_csv(args.concepts)
emb = pd.read_csv(args.embeddings)

timeline_counts = final_table.groupby("lesion_id")["timepoint"].nunique()
valid_lesions_min2 = timeline_counts[timeline_counts >= 2].index

final_table_min2 = final_table[
    final_table["lesion_id"].isin(valid_lesions_min2)
].copy()

prefix = os.environ.get("TBP_IMAGE_ROOT", "").rstrip("/")
final_table_min2["image_path_normalized"] = final_table_min2["image_path"]
if prefix:
    final_table_min2["image_path_normalized"] = final_table_min2["image_path"].str.replace(
        prefix + "/", "", regex=False
    )
final_table_min2["image_path_normalized"] = final_table_min2["image_path_normalized"].str.strip()
emb["image_path"] = emb["image_path"].str.strip()

# merge with the embeddings
merged_table = final_table_min2.merge(
    emb[["image_path", "embedding"]].rename(columns={"image_path": "image_path_normalized"}),
    on="image_path_normalized",
    how="left"
)

print("Embeddings found:", merged_table["embedding"].notna().sum())
print("Embeddings missing:", merged_table["embedding"].isna().sum())

merged_table = merged_table.drop(columns=["image_path_normalized"])

merged_table.to_csv(args.out, index=False)

print(merged_table.head())
