# -*- coding: utf-8 -*-
"""Lesion-level k-means undersampling of the negative (benign) lesions.

Every benign lesion is described by its mean PanDerm embedding (reduced by PCA) and its mean concept scores
(standardized); MiniBatchKMeans with N_CENTROIDS clusters runs on these vectors, and the real lesion nearest
to each centroid is kept with all its tiles. All tiles of the positive lesions are kept. Tiles without an
embedding (the images missing from the UQ release) are left out. Writes balanced_sample_<i>.csv (identical
copies) and undersampling_summary.txt to --output_dir.

The cross-validated protocol (cv/run_cv.py, --imbalance kmeans_aug) repeats this selection on the training
lesions of every fold; this script gives the table from which the augmented positives are made
(augment_positives.py).
"""
import argparse
import ast
import os

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler

N_CENTROIDS      = 5000    # number of benign lesions kept
PCA_DIM          = 50      # PCA dimensions for the embeddings (None = no PCA)
INCLUDE_CONCEPTS = True    # add the concept scores to the feature vector
N_SAMPLES        = 3       # number of identical copies written
RANDOM_STATE     = 42      # fixed seed for reproducibility
TARGET_COL       = "Diagnosis"   # "benign" or a high-risk diagnosis
LESION_ID_COL    = "lesion_id"
EMBEDDING_COL    = "embedding"
CONCEPT_COLS     = [
    "pigment network", "blue whitish veil", "vascular structures",
    "pigmentation", "streaks", "dots and globules", "regression structure"
]


def parse_embedding(emb_str):
    if isinstance(emb_str, (list, np.ndarray)):
        return np.array(emb_str, dtype=np.float32)
    return np.array(ast.literal_eval(emb_str), dtype=np.float32)


def build_lesion_vectors(df_benign: pd.DataFrame):
    print("  Parsing embeddings...")
    df_benign = df_benign.copy()
    df_benign["_emb_parsed"] = df_benign[EMBEDDING_COL].apply(parse_embedding)

    lesion_ids = df_benign[LESION_ID_COL].unique().tolist()
    grouped = df_benign.groupby(LESION_ID_COL)

    print(f"  Averaging {len(lesion_ids)} benign lesions (mean per lesion)...")
    emb_list = []
    for lid in lesion_ids:
        group = grouped.get_group(lid)
        mean_emb = np.stack(group["_emb_parsed"].values).mean(axis=0)
        emb_list.append(mean_emb)
    embeddings = np.stack(emb_list)  # (n_lesions, 1024)

    if PCA_DIM is not None and PCA_DIM < embeddings.shape[1]:
        print(f"  PCA: {embeddings.shape[1]} -> {PCA_DIM} dimensions...")
        pca = PCA(n_components=PCA_DIM, random_state=RANDOM_STATE)
        embeddings = pca.fit_transform(embeddings).astype(np.float32)
        explained = pca.explained_variance_ratio_.sum()
        print(f"  Variance explained by PCA: {explained:.1%}")

    if INCLUDE_CONCEPTS:
        concept_list = []
        for lid in lesion_ids:
            group = grouped.get_group(lid)
            mean_concepts = group[CONCEPT_COLS].values.astype(np.float32).mean(axis=0)
            concept_list.append(mean_concepts)
        concepts = np.stack(concept_list)
        scaler = StandardScaler()
        concepts = scaler.fit_transform(concepts).astype(np.float32)
        lesion_features = np.concatenate([embeddings, concepts], axis=1)
        print(f"  Feature vector final: {lesion_features.shape[1]} dim "
              f"(PCA {PCA_DIM} + {len(CONCEPT_COLS)} concepts)")
    else:
        lesion_features = embeddings
        print(f"  Feature vector final: {lesion_features.shape[1]} dim (PCA only)")

    return lesion_features, lesion_ids


def kmeans_select_lesions(lesion_features, lesion_ids, n_centroids, random_state):
    n_clusters = min(n_centroids, len(lesion_ids))
    if n_clusters < n_centroids:
        print(f" Only {len(lesion_ids)} benign lesions available, "
              f"using {n_clusters} centroids instead of {n_centroids}.")

    print(f"  K-Means (MiniBatch) with {n_clusters} centroids on {len(lesion_ids)} lesions...")
    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        batch_size=min(10000, len(lesion_ids)),
        max_iter=100,
        n_init=3,
        verbose=0,
    )
    labels = kmeans.fit_predict(lesion_features)
    centroids = kmeans.cluster_centers_

    print("  Finding the nearest real lesion of every centroid...")
    selected_idx = []
    for c_idx in range(n_clusters):
        cluster_indices = np.where(labels == c_idx)[0]
        if len(cluster_indices) == 0:
            continue
        diffs = lesion_features[cluster_indices] - centroids[c_idx]
        dists = np.einsum("ij,ij->i", diffs, diffs)
        nearest = cluster_indices[np.argmin(dists)]
        selected_idx.append(nearest)

    selected_idx = list(set(selected_idx))
    return [lesion_ids[i] for i in selected_idx]


def main(input_path, output_dir, n_centroids):
    os.makedirs(output_dir, exist_ok=True)

    # load the data
    print(f"\n[1/5] Loading dataset: {input_path}")
    df = pd.read_csv(input_path, low_memory=False, encoding="latin-1")
    # tiles without an embedding (images missing from the release) cannot be described: leave them out
    no_embedding = df[EMBEDDING_COL].isna()
    if no_embedding.any():
        print(f"  Rows without an embedding (image missing), left out: {int(no_embedding.sum())}")
        df = df[~no_embedding].reset_index(drop=True)

    n_malign_rows = (df[TARGET_COL] != "benign").sum()
    n_benign_rows = (df[TARGET_COL] == "benign").sum()
    n_malign_les  = df[df[TARGET_COL] != "benign"][LESION_ID_COL].nunique()
    n_benign_les  = df[df[TARGET_COL] == "benign"][LESION_ID_COL].nunique()

    print(f"  Total rows: {len(df)}")
    print(f"  Positive rate (rows):     {n_malign_rows/len(df):.4%}")
    print(f"  Positive rate (lesions):  {n_malign_les/(n_malign_les+n_benign_les):.4%}")

    malign_lesion_ids = set(
    df[df[TARGET_COL] != "benign"][LESION_ID_COL].unique())

    # all rows of a lesion with any non-benign row count as positive, whatever the diagnosis of each row
    df_malign = df[df[LESION_ID_COL].isin(malign_lesion_ids)].copy().reset_index(drop=True)
    df_benign = df[~df[LESION_ID_COL].isin(malign_lesion_ids)].copy().reset_index(drop=True)
    
    # lesion vectors of the benign lesions
    print(f"\n[2/5] Building lesion vectors for {n_benign_les} benign lesions...")
    lesion_features, lesion_ids = build_lesion_vectors(df_benign)

    # lesion-level k-means
    print(f"\n[3/5] K-Means undersampling (target: {n_centroids} benign lesions)...")
    selected_lesion_ids = kmeans_select_lesions(
        lesion_features, lesion_ids, n_centroids, RANDOM_STATE
    )
    print(f"  Benign lesions selected: {len(selected_lesion_ids)}")

    # expand: all tiles of the selected lesions
    print(f"\n[4/5] Expanding to all rows of the selected lesions...")
    df_benign_selected = df_benign[
        df_benign[LESION_ID_COL].isin(set(selected_lesion_ids))
    ].copy().reset_index(drop=True)

    n_rows_sel = len(df_benign_selected)
    print(f"  Benign rows selected: {n_rows_sel} "
          f"(~{n_rows_sel/len(selected_lesion_ids):.1f} tiles per lesion on average)")

    # build and save the balanced table
    print(f"\n[5/5] Building the balanced table and saving {N_SAMPLES} copies...")
    df_balanced = pd.concat([df_malign, df_benign_selected], ignore_index=True)
    df_balanced = df_balanced.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    df_balanced = df_balanced.drop_duplicates(subset=["image_path"])
    df_balanced = df_balanced.sort_values(by=[LESION_ID_COL, "timepoint"], ascending=[True, True]).reset_index(drop=True)

    n_mal_f   = (df_balanced[TARGET_COL] != "benign").sum()
    n_ben_f   = (df_balanced[TARGET_COL] == "benign").sum()
    n_mal_l_f = df_balanced[df_balanced[TARGET_COL] != "benign"][LESION_ID_COL].nunique()
    n_ben_l_f = df_balanced[df_balanced[TARGET_COL] == "benign"][LESION_ID_COL].nunique()

    print(f"  Total rows: {len(df_balanced)}")
    print(f"  Positive: {n_mal_f} rows, {n_mal_l_f} lesions")
    print(f"  Benign: {n_ben_f} rows, {n_ben_l_f} lesions")
    print(f"  Positive rate (rows): {n_mal_f/len(df_balanced):.4%}")
    print(f"  Lesion ratio positive:benign = 1:{n_ben_l_f//max(1,n_mal_l_f)}")

    saved_paths = []
    for i in range(1, N_SAMPLES + 1):
        out_path = os.path.join(output_dir, f"balanced_sample_{i}.csv")
        df_balanced.to_csv(out_path, index=False)
        saved_paths.append(out_path)
        print(f"  Saved: {out_path}")

    # check that the copies are identical
    for p in saved_paths[1:]:
        df_check = pd.read_csv(p, low_memory=False)
        assert list(df_check[LESION_ID_COL]) == list(df_balanced[LESION_ID_COL]), \
            f"Sample {p} differs from sample 1!"
    print("  All copies are identical.")

    # summary
    summary_path = os.path.join(output_dir, "undersampling_summary.txt")
    with open(summary_path, "w") as f:
        f.write("=== Clustering-based Undersampling Summary ===\n\n")
        f.write(f"Input: {input_path}\n")
        f.write(f"Original: {len(df)} rows | "
                f"positive: {n_malign_rows} rows / {n_malign_les} lesions | "
                f"benign: {n_benign_rows} rows / {n_benign_les} lesions\n")
        f.write(f"Positive rate original: {n_malign_rows/len(df):.4%} (rows), "
                f"{n_malign_les/(n_malign_les+n_benign_les):.4%} (lesions)\n\n")
        f.write(f"Method: K-Means clustering undersampling at the LESION level\n")
        f.write(f"  n_centroids: {n_centroids}\n")
        f.write(f"  PCA dim: {PCA_DIM}\n")
        f.write(f"  Include concepts: {INCLUDE_CONCEPTS}\n")
        f.write(f"  Random state: {RANDOM_STATE}\n\n")
        f.write(f"Balanced: {len(df_balanced)} rows | "
                f"positive: {n_mal_f} rows / {n_mal_l_f} lesions | "
                f"benign: {n_ben_f} rows / {n_ben_l_f} lesions\n")
        f.write(f"Positive rate balanced: {n_mal_f/len(df_balanced):.4%} (rows)\n\n")
        f.write("Saved copies:\n")
        for p in saved_paths:
            f.write(f"  {p}\n")
    print(f"\n  Summary saved: {summary_path}")
    print("\nDone!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lesion-level k-means undersampling")
    parser.add_argument("--input", required=True, help="path of the full table (CSV)")
    parser.add_argument("--output_dir", default="./balanced_output",
                        help="output folder (default: ./balanced_output)")
    parser.add_argument("--n_centroids", type=int, default=N_CENTROIDS,
                        help=f"number of benign lesions to keep (default: {N_CENTROIDS})")
    args = parser.parse_args()

    main(args.input, args.output_dir, args.n_centroids)