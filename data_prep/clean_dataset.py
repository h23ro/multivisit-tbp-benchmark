import argparse
import numpy as np
import pandas as pd

COLS_TO_DROP = [
    # Dermoscopy
    "Corresponding_Dermoscopic_Image_ID",
    "has_corresponding_dermoscopy",
    "Dermoscopic_Image_ID",
    "dermo_image_path",
    "dermo_image_exists",
    "Dermo_Lesion_Exact_Location",
    "Dermo_Lesion_Simple_Location",
    "Dermo_Diagnosis",
    "Dermo_Histopathologic_Result",
    "Dermo_Camera",
    # Image metadata
    "tile_image_exists",
    "modality",
    # Study admin
    "cohort",
    "Study_arm",
]

"""
Derives numeric features from Lesion_Simple_Location and Lesion_Exact_Location,
then drops the original text columns.

Output features:
  loc_risk_score   : ordinal 0-3 clinical risk per anatomical zone
  loc_simple_*     : one-hot per zone (7 columns)
  loc_is_upper     : 1=upper/top, 0=lower/bottom, 0.5=whole limb/middle
  loc_is_back      : 1 if posterior trunk
  loc_laterality   : 0=left, 1=right, 0.5=midline/unknown
"""
def encode_lesion_location(df):
    df = df.copy()

    risk_map = {
        "Torso Back":  3,
        "Head & Neck": 3,
        "Torso Front": 2,
        "Left Arm":    1,
        "Right Arm":   1,
        "Left Leg":    1,
        "Right Leg":   1,
        "Unknown":     np.nan,
    }
    one_hot_zones = [
        "Left Arm", "Left Leg", "Right Arm", "Right Leg",
        "Torso Back", "Torso Front", "Head & Neck",
    ]

    if "Lesion_Simple_Location" in df.columns:
        simple = df["Lesion_Simple_Location"].astype(str).str.strip()
        df["loc_risk_score"] = simple.map(risk_map)
        for zone in one_hot_zones:
            df["loc_simple_" + zone] = (simple == zone).astype(int)
        df = df.drop(columns=["Lesion_Simple_Location"])
    else:
        df["loc_risk_score"] = np.nan
        for zone in one_hot_zones:
            df["loc_simple_" + zone] = 0

    if "Lesion_Exact_Location" in df.columns:
        exact = df["Lesion_Exact_Location"].astype(str).str.strip()

        def parse_upper(val):
            v = val.lower()
            if "upper" in v or "top" in v:
                return 1.0
            if "lower" in v or "bottom" in v:
                return 0.0
            if "middle" in v:
                return 0.5
            return 0.5

        df["loc_is_upper"]   = exact.apply(parse_upper)
        df["loc_is_back"]    = exact.str.lower().str.contains("back").astype(int)

        def parse_laterality(val):
            v = val.lower()
            if v.startswith("left"):
                return 0.0
            if v.startswith("right"):
                return 1.0
            return 0.5  # torso / head & neck / unknown

        df["loc_laterality"] = exact.apply(parse_laterality)
        df = df.drop(columns=["Lesion_Exact_Location"])
    else:
        df["loc_is_upper"]   = 0.5
        df["loc_is_back"]    = 0
        df["loc_laterality"] = 0.5

    return df


def encode_clinical_columns(df):
    df = df.copy()

    # Strip whitespace on all string columns
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype(str).str.strip()

    age_map = {
        "24-35": 29.5,
        "36-45": 40.5,
        "46-55": 50.5,
        "56-65": 60.5,
        "66+":   70.0,
    }
    if "Age_at_first_visit" in df.columns:
        df["Age_at_first_visit"] = df["Age_at_first_visit"].map(age_map)

    # Skin colour: ordinal
    skin_map = {"fair": 0, "medium": 1, "olive": 2}
    for col in ["Innate_skin_colour", "Facultative_skin_colour"]:
        if col in df.columns:
            df[col] = df[col].str.lower().map(skin_map)

    # Sun exposure: ordinal
    if "Leisure_sun_exposure" in df.columns:
        df["Leisure_sun_exposure"] = df["Leisure_sun_exposure"].str.lower().map(
            {"low": 0, "medium": 1, "high": 2}
        )

    if "Occupational_sun_exposure" in df.columns:
        df["Occupational_sun_exposure"] = df["Occupational_sun_exposure"].str.lower().map(
            {"mainly indoor": 0, "both indoor and outdoor": 1, "mainly outdoor": 2}
        )

    # Sunburn history: midpoints of each range
    burn_map = {
        "never":       0,
        "1-5 times":   3,
        "6-10 times":  8,
        "11-20 times": 15,
        "21-50 times": 35,
        "50+":         60,
    }
    burn_cols = ["Child_sunburn_history", "Teen_sunburn_history", "Adult_sunburn_history"]
    for col in burn_cols:
        if col in df.columns:
            df[col] = df[col].str.lower().map(burn_map)

    # Cumulative UV damage proxy
    available_burn_cols = [c for c in burn_cols if c in df.columns]
    if available_burn_cols:
        df["Total_sunburn_score"] = df[available_burn_cols].sum(axis=1, skipna=True)

    # Cancer excisions: midpoints; "no" / missing -> 0
    cancer_map = {
        "no": 0, "none": 0, "0": 0,
        "1 skin cancer":    1,
        "2-10 skin cancer": 5,
        "10-20 skin cancer": 15,
        "20+ skin cancers": 25,
    }
    if "Participant_cancer_excision" in df.columns:
        df["Participant_cancer_excision"] = (
            df["Participant_cancer_excision"].str.lower()
            .map(cancer_map)
            .fillna(0)
        )

    # Family history: binary
    if "Family_history_of_melanoma" in df.columns:
        df["Family_history_of_melanoma"] = (
            df["Family_history_of_melanoma"].str.lower().map({"yes": 1, "no": 0})
        )

    # Freckling score and naevi count: numeric
    if "Total_frecklilng_score" in df.columns:
        df["Total_frecklilng_score"] = pd.to_numeric(df["Total_frecklilng_score"], errors="coerce")

    if "Number_of_naevi" in df.columns:
        df["Number_of_naevi"] = pd.to_numeric(df["Number_of_naevi"], errors="coerce")
        df["Number_of_naevi"] = np.log1p(df["Number_of_naevi"])

    # Nominal columns: one-hot
    nominal_cols = [c for c in ["Gender", "Eye_colour", "Hair_colour", "Ancestry"] if c in df.columns]
    if nominal_cols:
        df = pd.get_dummies(df, columns=nominal_cols, dummy_na=False, drop_first=True)

    return df


def clean(input_csv, output_csv):
    print("Reading: " + input_csv)
    df = pd.read_csv(input_csv, low_memory=False)
    print("Initial shape:  " + str(df.shape))

    # 1. Drop unwanted columns
    present = [c for c in COLS_TO_DROP if c in df.columns]
    absent  = [c for c in COLS_TO_DROP if c not in df.columns]
    if absent:
        print("  Not found (skip): " + str(absent))
    df = df.drop(columns=present)
    print("  Dropped (" + str(len(present)) + "): " + str(present))

    # 2. Encode lesion location (drops original text columns)
    df = encode_lesion_location(df)
    loc_cols = [c for c in df.columns if c.startswith("loc_")]
    print("  loc_* features added: " + str(loc_cols))

    # 3. Encode clinical columns
    df = encode_clinical_columns(df)

    print("Final shape:    " + str(df.shape))

    # NaN report
    nan_counts = df.isna().sum()
    nan_counts = nan_counts[nan_counts > 0]
    if not nan_counts.empty:
        print("\nNaNs remaining (will be imputed in pipeline):")
        print(nan_counts.to_string())
    else:
        print("\nNo NaNs remaining.")

    df.to_csv(output_csv, index=False)
    print("\nSaved: " + output_csv)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  default="uq_balanced_final.csv")
    parser.add_argument("--output", default="final_uq_dataset_clean.csv")
    args = parser.parse_args()
    clean(args.input, args.output)