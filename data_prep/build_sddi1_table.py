"""SDDI1 table: the ISIC metadata of the images, merged with their concept scores and PanDerm embeddings.

Inputs: the SDDI1 metadata CSV (isic_id, lesion_id, ...), the concept scores (CSV with image_path and the
seven concept columns) and the PanDerm embeddings (CSV with image_path and emb_* columns). The ISIC id is
taken from the image path. Images of the same lesion are numbered 1, 2, ... in their metadata order
(column 'timestamp'). The output is read by cv/repeatability_icc.py for the lesion of every image.
"""
import argparse

import pandas as pd

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--metadata", required=True, help="SDDI1 metadata.csv")
parser.add_argument("--concepts", required=True, help="concept scores (CSV with image_path)")
parser.add_argument("--embeddings", required=True, help="PanDerm embeddings (CSV with image_path, emb_*)")
parser.add_argument("--out", default="final_sddi1.csv")
args = parser.parse_args()

metadata = pd.read_csv(args.metadata)
concept_scores = pd.read_csv(args.concepts)
embeddings = pd.read_csv(args.embeddings)

# ISIC id from the image path
concept_scores["isic_id"] = concept_scores["image_path"].str.extract(r"(ISIC_\d+)")
embeddings["isic_id"] = embeddings["image_path"].str.extract(r"(ISIC_\d+)")

# drop image_path from the concept scores and the embeddings
concept_scores = concept_scores.drop(columns=["image_path"], errors="ignore")
embeddings = embeddings.drop(columns=["image_path"], errors="ignore")

# merge
merged_df = metadata.merge(concept_scores, on="isic_id", how="left")
merged_df = merged_df.merge(embeddings, on="isic_id", how="left")

# drop columns that are not needed
merged_df = merged_df.drop(columns=["attribution", "copyright_license"], errors="ignore")

# sort by lesion id
merged_df = merged_df.sort_values(by="lesion_id", kind="stable").reset_index(drop=True)

# image number within each lesion
merged_df["timestamp"] = merged_df.groupby("lesion_id").cumcount() + 1

# column order: isic_id, lesion_id, timestamp, then the rest
columns = merged_df.columns.tolist()

ordered_columns = ["isic_id", "lesion_id", "timestamp"]
remaining_columns = [col for col in columns if col not in ordered_columns]

merged_df = merged_df[ordered_columns + remaining_columns]

merged_df.to_csv(args.out, index=False)
