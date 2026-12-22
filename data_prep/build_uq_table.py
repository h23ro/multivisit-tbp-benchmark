"""Tile table of the UQ release: one row per tile, with lesion timelines, participant metadata and
dermoscopy links.

Tiles of the same lesion at different visits are linked through the release's
"Corresponding_LesionID_for_next_*" columns (connected components), which gives a lesion_id per tile.

Outputs (in --out-dir):
  multimodal_longitudinal_table.csv     all tiles
  multimodal_longitudinal_table_v2.csv  tiles of the lesions imaged at two or more timepoints
  lesion_timeline_summary.csv           one row per lesion

    python data_prep/build_uq_table.py --data-dir <UQ release>/data --out-dir $TBP_WORK/tables
"""
import argparse
from pathlib import Path
import re
import pandas as pd

_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_parser.add_argument("--data-dir", required=True,
                     help="the 'data' folder of the UQ release (Tile Images, Dermoscopic Images, Participant's Metadata.xlsx)")
_parser.add_argument("--out-dir", required=True, help="folder for the output tables")
_args = _parser.parse_args()

DATA_DIR = Path(_args.data_dir)
OUTPUT_DIR = Path(_args.out_dir)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TILE_DIR = DATA_DIR / "Tile Images"
DERMO_DIR = DATA_DIR / "Dermoscopic Images"

GENERAL_TILE_FILE = TILE_DIR / "General Tile images with link to dermoscopic images.xlsx"
HIGHRISK_TILE_FILE = TILE_DIR / "HighRisk Tile images with link to dermoscopic images.xlsx"

GENERAL_DERMO_FILE = DERMO_DIR / "General Dermosopic images.xlsx"
HIGHRISK_DERMO_FILE = DERMO_DIR / "HighRisk Dermoscopic images.xlsx"

PARTICIPANT_FILE = DATA_DIR / "Participant's Metadata.xlsx"

GENERAL_TILE_IMAGE_DIR = DATA_DIR / "Tile Images" / "General tile"
HIGHRISK_TILE_IMAGE_DIR = DATA_DIR / "Tile Images" / "HighRisk tile"

GENERAL_DERMO_IMAGE_DIR = DATA_DIR / "Dermoscopic Images" / "General"
HIGHRISK_DERMO_IMAGE_DIR = DATA_DIR / "Dermoscopic Images" / "HighRisk"

OUTPUT_FILE = OUTPUT_DIR / "multimodal_longitudinal_table.csv"
OUTPUT_FILE2 = OUTPUT_DIR / "multimodal_longitudinal_table_v2.csv"

def parse_participant_visit(participant_visit: str):
    # input: General1_visit2 / HighRisk15_visit5
    # Output: participant_number = 'General1' or 'HighRisk15',  visit_number = 2 or 5
    if pd.isna(participant_visit):
        return pd.Series([pd.NA, pd.NA])

    match = re.match(r"^(.*)_visit(\d+)$", str(participant_visit).strip())
    if not match:
        return pd.Series([pd.NA, pd.NA])

    participant_number = match.group(1)
    visit_number = int(match.group(2))
    return pd.Series([participant_number, visit_number])


def add_image_paths_tile(df: pd.DataFrame, base_dir: Path):
    df = df.copy()

    if df.empty:
        df["tile_folder"] = pd.Series(dtype="object")
        df["image_filename"] = pd.Series(dtype="object")
        df["image_path"] = pd.Series(dtype="object")
        return df

    df["tile_folder"] = df["Participant_visit"].astype(str) + "_tiles"
    df["image_filename"] = (
        df["Participant_visit"].astype(str)
        + "_"
        + df["Uniqie_ID"].astype(str)
        + ".png"
    )

    df["image_path"] = df.apply(
        lambda row: str(base_dir / row["tile_folder"] / row["image_filename"]),
        axis=1
    )

    return df

def add_image_paths_dermo(df: pd.DataFrame, base_dir: Path):
    df = df.copy()

    if df.empty:
        df["dermo_image_path"] = pd.Series(dtype="object")
        return df

    df["dermo_image_path"] = df["Dermoscopic_Image_ID"].apply(
        lambda x: str(base_dir / str(x)) if pd.notna(x) else pd.NA
    )
    return df

class UnionFind:
    # helper to group tile images that belong to the same lesion over time
    def __init__(self):
        self.parent = {}

    def find(self, x):
        if x not in self.parent:
            self.parent[x] = x
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a, b):
        if pd.isna(a) or pd.isna(b):
            return
        ra = self.find(a)
        rb = self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def build_longitudinal_lesion_ids(df: pd.DataFrame):
    df = df.copy()

    next_cols = [c for c in df.columns if c.startswith("Corresponding_LesionID_for_next_")]

    # Normalize current IDs
    df["Uniqie_ID"] = df["Uniqie_ID"].astype("string").str.strip()

    # Normalize future-link columns
    for col in next_cols:
        df[col] = df[col].astype("string").str.strip()
        df[col] = df[col].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})

    uf = UnionFind()

    current_ids = set(df["Uniqie_ID"].dropna())

    # Register all current tile IDs
    for uid in current_ids:
        uf.find(uid)

    # Create edges current -> future linked tile IDs
    for _, row in df.iterrows():
        current_id = row["Uniqie_ID"]

        if pd.isna(current_id):
            continue

        for col in next_cols:
            future_id = row[col]

            if pd.isna(future_id):
                continue

            if future_id in current_ids:
                uf.union(current_id, future_id)

    # Map each current image to its connected component root
    df["lesion_component_root"] = df["Uniqie_ID"].apply(lambda x: uf.find(x) if pd.notna(x) else pd.NA)

    # Deterministic lesion IDs
    unique_roots = sorted(df["lesion_component_root"].dropna().unique())
    root_to_lesion_id = {
        root: f"LESION_{i:06d}"
        for i, root in enumerate(unique_roots, start=1)
    }

    df["lesion_id"] = df["lesion_component_root"].map(root_to_lesion_id)

    return df


# Load files
tiles_general = pd.read_excel(GENERAL_TILE_FILE)
tiles_highrisk = pd.read_excel(HIGHRISK_TILE_FILE)

dermo_general = pd.read_excel(GENERAL_DERMO_FILE)
dermo_highrisk = pd.read_excel(HIGHRISK_DERMO_FILE, sheet_name=0)

participants = pd.read_excel(PARTICIPANT_FILE)

# Standardize column names
# Add cohort labels
tiles_general["cohort"] = "General"
tiles_highrisk["cohort"] = "HighRisk"

dermo_general["cohort"] = "General"
dermo_highrisk["cohort"] = "HighRisk"

# The tile files use different column names for the dermoscopy link
tiles_general = tiles_general.rename(columns={
    "Corresponding_Dermoscopic_Image_ID*(ParticipantID_LesionID_visitID)": "Corresponding_Dermoscopic_Image_ID"
})

tiles_highrisk = tiles_highrisk.rename(columns={
    "Corresponding_Dermoscopic": "Corresponding_Dermoscopic_Image_ID"
})

# Standardize dermoscopy ID column
dermo_general = dermo_general.rename(columns={
    "Dermoscopic_Image_ID*(ParticipantID_LesionID_visitID)": "Dermoscopic_Image_ID",
    "Histopathologic_Result.1": "Histopathologic_Result_Flag",
    "Histopathologic_Result": "Diagnosis_Basis"
})

dermo_highrisk = dermo_highrisk.rename(columns={
    "Dermoscopic_Image_ID*(ParticipantID_LesionID_visitID)": "Dermoscopic_Image_ID"
})

# Some files may not have the same columns; align with concat
tiles = pd.concat([tiles_general, tiles_highrisk], ignore_index=True, sort=False)
dermo = pd.concat([dermo_general, dermo_highrisk], ignore_index=True, sort=False)

# Parse participant + visit
tiles[["Participant_Number", "visit_number"]] = tiles["Participant_visit"].apply(parse_participant_visit)

# make a clearer timepoint column name
tiles["timepoint"] = tiles["visit_number"]


# BUILD LONGITUDINAL LESION ID
tiles = build_longitudinal_lesion_ids(tiles)

tiles_general_mask = tiles["cohort"] == "General"
tiles_highrisk_mask = tiles["cohort"] == "HighRisk"

tiles_general_part = add_image_paths_tile(tiles.loc[tiles_general_mask], GENERAL_TILE_IMAGE_DIR)
tiles_highrisk_part = add_image_paths_tile(tiles.loc[tiles_highrisk_mask], HIGHRISK_TILE_IMAGE_DIR)

tiles = pd.concat([tiles_general_part, tiles_highrisk_part], ignore_index=True)

# Add dermoscopy image path
dermo_general_mask = dermo["cohort"] == "General"
dermo_highrisk_mask = dermo["cohort"] == "HighRisk"

dermo_general_part = add_image_paths_dermo(dermo.loc[dermo_general_mask], GENERAL_DERMO_IMAGE_DIR)
dermo_highrisk_part = add_image_paths_dermo(dermo.loc[dermo_highrisk_mask], HIGHRISK_DERMO_IMAGE_DIR)

dermo = pd.concat([dermo_general_part, dermo_highrisk_part], ignore_index=True)

# Merge with participant metadata
data = tiles.merge(
    participants,
    on="Participant_Number",
    how="left"
)

# Merge with dermoscopic metadata
dermo_subset_cols = [
    "Dermoscopic_Image_ID",
    "Lesion_Exact_Location",
    "Lesion_Simple_Location",
    "Diagnosis",
    "Histopathologic_Result",
    "Diagnosis_Basis",
    "Histopathologic_Result_Flag",
    "Camera",
    "dermo_image_path",
    "cohort"
]

dermo_subset_cols = [c for c in dermo_subset_cols if c in dermo.columns]

data = data.merge(
    dermo[dermo_subset_cols].rename(columns={
        "Lesion_Exact_Location": "Dermo_Lesion_Exact_Location",
        "Lesion_Simple_Location": "Dermo_Lesion_Simple_Location",
        "Diagnosis": "Dermo_Diagnosis",
        "Histopathologic_Result": "Dermo_Histopathologic_Result",
        "Camera": "Dermo_Camera",
        "cohort": "dermo_cohort"
    }),
    left_on="Corresponding_Dermoscopic_Image_ID",
    right_on="Dermoscopic_Image_ID",
    how="left"
)

# Add useful columns
data["modality"] = "tile"
data["has_corresponding_dermoscopy"] = data["Corresponding_Dermoscopic_Image_ID"].notna()

# file existence checks
data["tile_image_exists"] = data["image_path"].apply(lambda p: Path(p).exists() if pd.notna(p) else False)
if "dermo_image_path" in data.columns:
    data["dermo_image_exists"] = data["dermo_image_path"].apply(lambda p: Path(p).exists() if pd.notna(p) else False)

# Sort for easier inspection
data = data.sort_values(["Participant_Number", "lesion_id", "timepoint", "Uniqie_ID"]).reset_index(drop=True)

#Select final columns
final_columns = [
    # identity / longitudinal structure
    "Participant_Number",
    "Participant_visit",
    "visit_number",
    "timepoint",
    "lesion_id",
    "Uniqie_ID",

    # image
    "image_path",
    "tile_image_exists",
    "modality",
    "cohort",

    # lesion metadata from tile file
    "Lesion_Exact_Location",
    "Lesion_Simple_Location",
    "Diagnosis",
    "Diagnosis_Basis",
    "Histopathologic_Result",
    "Corresponding_Dermoscopic_Image_ID",
    "has_corresponding_dermoscopy",

    # dermoscopy linkage / metadata
    "Dermoscopic_Image_ID",
    "dermo_image_path",
    "dermo_image_exists",
    "Dermo_Lesion_Exact_Location",
    "Dermo_Lesion_Simple_Location",
    "Dermo_Diagnosis",
    "Dermo_Histopathologic_Result",
    "Dermo_Camera",

    # participant metadata
    "Study_arm",
    "Age_at_first_visit",
    "Gender",
    "Eye_colour",
    "Hair_colour",
    "Innate_skin_colour",
    "Facultative_skin_colour",
    "Total_frecklilng_score",
    "Occupational_sun_exposure",
    "Leisure_sun_exposure",
    "Child_sunburn_history",
    "Teen_sunburn_history",
    "Adult_sunburn_history",
    "Participant_cancer_excision",
    "Family_history_of_melanoma",
    "Ancestry",
    "Number_of_naevi",
]

final_columns = [c for c in final_columns if c in data.columns]

final_table = data[final_columns].copy()

# Save table with all data
final_table.to_csv(OUTPUT_FILE, index=False)

# Save table only with lesions that have at least 2 distinct timepoints
timeline_counts = final_table.groupby("lesion_id")["timepoint"].nunique()
valid_lesions_min2 = timeline_counts[timeline_counts >= 2].index

final_table_min2 = final_table[final_table["lesion_id"].isin(valid_lesions_min2)].copy()
final_table_min2.to_csv(OUTPUT_FILE2, index=False)

# lesion-level summary table
lesion_summary = (
    final_table.groupby(["Participant_Number", "lesion_id"])
    .agg(
        first_visit=("timepoint", "min"),
        last_visit=("timepoint", "max"),
        n_timepoints=("timepoint", "nunique"),
        n_images=("Uniqie_ID", "count"),
        has_dermoscopy=("has_corresponding_dermoscopy", "max"),
        diagnosis=("Diagnosis", "first"),
        lesion_location=("Lesion_Simple_Location", "first"),
    )
    .reset_index()
)

lesion_summary.to_csv(OUTPUT_DIR / "lesion_timeline_summary.csv", index=False)

print("Saved:", OUTPUT_FILE)
print("Saved:", OUTPUT_FILE2)
print("Saved:", OUTPUT_DIR / "lesion_timeline_summary.csv")
print(final_table.head())
print("Rows:", len(final_table))
print("Participants:", final_table["Participant_Number"].nunique())
print("Lesion timelines:", final_table["lesion_id"].nunique())
