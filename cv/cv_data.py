#!/usr/bin/env python3
"""Data layer of the cross-validated protocol.

build:  python cv_data.py build --initial-csv ... --final-csv ... --out cache_dir
        Parses the protocol tables once into a compact cache:
          visits.pkl / panderm.npy             eligible original visits (one row per lesion and timepoint)
          aug_visits.pkl / aug_panderm.npy      augmented visits of the high-risk lesions (training only)
          lesions.pkl                           one row per eligible lesion, with the flags of the cuts and strata
          build_report.json
folds:  python cv_data.py folds --cache cache_dir --out folds.json [--n-splits 5 --n-repeats 3]
        Participant-level stratified folds (strata: has a high-risk lesion x cohort), each with an
        inner validation part of the training participants for early stopping and thresholds.

Definitions:
  - eligible lesion: an original lesion with at least 2 distinct timepoints;
  - one visit per lesion and timepoint (first row after sorting by timepoint, visit_number, Uniqie_ID);
    an augmented visit is the transform of the tile of that visit;
  - target: high-risk diagnosis (HIGH_RISK_LABELS) at any visit of the lesion;
  - 39 metadata features from data_prep/clean_dataset.py (cohort and study arm excluded);
  - exact duplicate table rows are dropped; tiles without an image are excluded.

If the tables hold absolute image paths and the feature files (npz, from features/) paths relative to a
data folder, set TBP_IMAGE_ROOT to that folder: it is removed from every image path before matching.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "data_prep"))
from clean_dataset import encode_clinical_columns, encode_lesion_location  # noqa: E402

CONCEPT_COLS = [
    "pigment network",
    "blue whitish veil",
    "vascular structures",
    "pigmentation",
    "streaks",
    "dots and globules",
    "regression structure",
]
HIGH_RISK_LABELS = {
    "melanoma",
    "basal cell carcinoma",
    "squamous cell carcinoma",
    "actinic keratosis",
    "atypical melanocytic proliferation",
}
AUG_SUFFIXES = ("flip_h", "rot90", "rot180", "rot270", "translate")
# optional data-folder prefix removed from image paths, so that absolute and relative paths match
IMAGE_ROOT = os.environ.get("TBP_IMAGE_ROOT", "").rstrip("/")
IMAGE_ROOT = IMAGE_ROOT + "/" if IMAGE_ROOT else ""
# columns kept as information (not model inputs)
INFO_COLS = [
    "Participant_Number", "Participant_visit", "visit_number", "timepoint", "lesion_id", "Uniqie_ID",
    "image_path", "cohort", "Study_arm", "Diagnosis", "Histopathologic_Result",
    "has_corresponding_dermoscopy", "Dermo_Diagnosis", "tile_image_exists",
]
NOT_METADATA = set(INFO_COLS) | set(CONCEPT_COLS) | {
    "embedding", "modality", "Corresponding_Dermoscopic_Image_ID", "Dermoscopic_Image_ID", "dermo_image_path",
    "dermo_image_exists", "Dermo_Lesion_Exact_Location", "Dermo_Lesion_Simple_Location",
    "Dermo_Histopathologic_Result", "Dermo_Camera", "base_lesion_id", "image_key", "row",
    "row_high_risk", "target",
}
MAX_VISITS = 7


def image_key(path: object) -> str:
    s = str(path)
    return (s.replace(IMAGE_ROOT, "") if IMAGE_ROOT else s).replace("\\", "/").strip()


def stable_seed(*parts: object) -> int:
    """Seed that does not change between processes (unlike Python's hash())."""
    return zlib.crc32("|".join(map(str, parts)).encode("utf-8")) & 0x7FFFFFFF


def is_yes(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"yes", "true", "1"})


def base_lesion_id(lesion_id: str) -> str:
    s = str(lesion_id)
    for suf in AUG_SUFFIXES:
        if s.endswith("__" + suf):
            return s[: -len(suf) - 2]
    return s


# -----------------------------------------------------------------------------
# Build
# -----------------------------------------------------------------------------

def _parse_vectors(texts: Sequence[str], dim: Optional[int]) -> np.ndarray:
    rows = []
    for t in texts:
        t = str(t).strip()
        v = np.fromstring(t[1:-1] if t.startswith("[") else t, sep=",", dtype=np.float32)
        rows.append(v)
    dims = {r.size for r in rows}
    if len(dims) != 1 or (dim is not None and dims != {dim}):
        raise ValueError(f"Inconsistent embedding sizes {sorted(dims)}")
    return np.stack(rows)


def read_table_with_embeddings(csv_path: Path, chunksize: int = 10000):
    frames, vecs = [], []
    t0 = time.time()
    for i, chunk in enumerate(pd.read_csv(csv_path, chunksize=chunksize, low_memory=False, dtype={"embedding": str})):
        vecs.append(_parse_vectors(chunk["embedding"].tolist(), None))
        frames.append(chunk.drop(columns=["embedding"]))
        if i % 5 == 0:
            print(f"  {csv_path.name}: {sum(len(f) for f in frames):,} rows ({time.time() - t0:.0f} s)", flush=True)
    return pd.concat(frames, ignore_index=True), np.concatenate(vecs)


def clean_metadata(df: pd.DataFrame) -> pd.DataFrame:
    info = df[[c for c in INFO_COLS if c in df.columns]].copy()
    work = df.drop(columns=[c for c in INFO_COLS if c in df.columns and c not in
                            ("Lesion_Simple_Location", "Lesion_Exact_Location")])
    work = encode_lesion_location(work)
    work = encode_clinical_columns(work)
    meta_cols = [c for c in work.columns if c not in NOT_METADATA and
                 (pd.api.types.is_numeric_dtype(work[c]) or pd.api.types.is_bool_dtype(work[c]))]
    out = pd.concat([info.reset_index(drop=True), work[meta_cols].astype(np.float32).reset_index(drop=True)], axis=1)
    out.attrs["metadata_cols"] = meta_cols
    return out


def build_cache(initial_csv: Path, final_csv: Path, out: Path) -> Dict[str, object]:
    out.mkdir(parents=True, exist_ok=True)
    report: Dict[str, object] = {"initial_csv": str(initial_csv), "final_csv": str(final_csv)}

    print(f"Reading {initial_csv} ...", flush=True)
    raw, emb = read_table_with_embeddings(initial_csv)
    report["table_rows"] = int(len(raw))
    concepts = raw[CONCEPT_COLS].astype(np.float32).reset_index(drop=True)
    df = clean_metadata(raw)
    meta_cols = df.attrs["metadata_cols"]
    df = pd.concat([df, concepts], axis=1)
    df["row_src"] = np.arange(len(df))
    df["image_key"] = df["image_path"].map(image_key)
    df["lesion_id"] = df["lesion_id"].astype(str)
    df["Participant_Number"] = df["Participant_Number"].astype(str)

    if "tile_image_exists" in df.columns:
        missing = ~is_yes(df["tile_image_exists"])
        report["rows_without_tile_image"] = int(missing.sum())
        df = df.loc[~missing]
    dup = df.duplicated(subset=["lesion_id", "timepoint", "image_key"], keep="first")
    report["exact_duplicate_rows_dropped"] = int(dup.sum())
    df = df.loc[~dup]

    dx = df["Diagnosis"].astype(str).str.strip().str.lower()
    df["row_high_risk"] = dx.isin(HIGH_RISK_LABELS).astype(np.int8)
    tp = df.groupby("lesion_id")["timepoint"].nunique()
    eligible = set(tp[tp >= 2].index)
    df = df.loc[df["lesion_id"].isin(eligible)]
    sort_cols = [c for c in ("lesion_id", "timepoint", "visit_number", "Uniqie_ID") if c in df.columns]
    df = df.sort_values(sort_cols, kind="stable").drop_duplicates(subset=["lesion_id", "timepoint"], keep="first")
    df = df.reset_index(drop=True)
    panderm = emb[df["row_src"].to_numpy()]
    df["row"] = np.arange(len(df))
    report.update({"eligible_visits": int(len(df)), "eligible_lesions": int(df["lesion_id"].nunique()),
                   "participants": int(df["Participant_Number"].nunique()), "metadata_cols": meta_cols})

    # lesion table
    g = df.groupby("lesion_id", sort=True)
    les = g.agg(
        participant=("Participant_Number", "first"),
        cohort=("cohort", "first"),
        study_arm=("Study_arm", "first"),
        n_visits=("timepoint", "size"),
        target=("row_high_risk", "max"),
    ).reset_index()
    les["verified_histopathology"] = g["Histopathologic_Result"].apply(lambda s: bool(is_yes(s).any())).values
    les["dermoscopy_linked"] = g["has_corresponding_dermoscopy"].apply(lambda s: bool(is_yes(s).any())).values
    first_dx = g["Diagnosis"].first().astype(str).str.strip().str.lower()
    les["first_visit_diagnosis"] = first_dx.values
    # positions (0-based, chronological) used by the cuts
    pos_first_hr, pos_last_dermo = [], []
    for _, gg in g:
        hr = gg["row_high_risk"].to_numpy()
        dm = is_yes(gg["has_corresponding_dermoscopy"]).to_numpy()
        pos_first_hr.append(int(np.argmax(hr)) if hr.any() else -1)
        pos_last_dermo.append(int(len(dm) - 1 - np.argmax(dm[::-1])) if dm.any() else -1)
    les["pos_first_high_risk"] = pos_first_hr
    les["pos_last_dermoscopy"] = pos_last_dermo
    les["target"] = les["target"].astype(np.int8)
    report.update({
        "positives": int(les["target"].sum()),
        "positive_participants": int(les.loc[les["target"] == 1, "participant"].nunique()),
        "verified_negatives": int(((les["target"] == 0) & les["verified_histopathology"]).sum()),
        "dermoscopy_linked_negatives": int(((les["target"] == 0) & les["dermoscopy_linked"]).sum()),
        "max_visits": int(les["n_visits"].max()),
    })

    df.drop(columns=["row_src"]).to_pickle(out / "visits.pkl")
    np.save(out / "panderm.npy", panderm.astype(np.float32))
    les.to_pickle(out / "lesions.pkl")
    print(json.dumps({k: v for k, v in report.items() if k != "metadata_cols"}), flush=True)

    # augmented visits of the high-risk lesions (embedding and concepts from FINAL; metadata from the
    # original visit of the same lesion and timepoint, of which the augmented tile is a transform)
    print(f"Reading {final_csv} ...", flush=True)
    fin, fin_emb = read_table_with_embeddings(final_csv)
    fin["lesion_id"] = fin["lesion_id"].astype(str)
    fin["base_lesion_id"] = fin["lesion_id"].map(base_lesion_id)
    is_aug = fin["lesion_id"] != fin["base_lesion_id"]
    pos_ids = set(les.loc[les["target"] == 1, "lesion_id"])
    keep = is_aug & fin["base_lesion_id"].isin(pos_ids)
    aug = fin.loc[keep, ["Participant_Number", "lesion_id", "base_lesion_id", "timepoint", "image_path"] + CONCEPT_COLS].copy()
    aug["_emb_idx"] = np.flatnonzero(keep.to_numpy())
    # a visit with several tiles of the lesion has several augmented tiles: keep the transform of the tile of
    # the original visit (augment_positives.py names it <tile name>__<transform><extension>)
    orig_tile = dict(zip(zip(df["lesion_id"], df["timepoint"]), df["image_key"].map(lambda k: k.rsplit("/", 1)[-1])))

    def other_tile(lesion: str, base: str, timepoint: object, path: object) -> bool:
        name = orig_tile.get((base, timepoint))
        if name is None:
            return True
        stem, ext = os.path.splitext(name)
        return image_key(path).rsplit("/", 1)[-1] != f"{stem}__{lesion[len(base) + 2:]}{ext}"

    aug["_other_tile"] = [other_tile(*r) for r in zip(aug["lesion_id"], aug["base_lesion_id"], aug["timepoint"], aug["image_path"])]
    aug = (aug.sort_values(["lesion_id", "timepoint", "_other_tile"], kind="stable")
              .drop_duplicates(subset=["lesion_id", "timepoint"], keep="first").reset_index(drop=True))
    aug_emb = fin_emb[aug["_emb_idx"].to_numpy()]
    aug = aug.drop(columns=["_emb_idx", "_other_tile"])
    aug["Participant_Number"] = aug["Participant_Number"].astype(str)
    aug["image_key"] = aug["image_path"].map(image_key)
    key = df.set_index(["lesion_id", "timepoint"])["row"]
    aug["orig_row"] = [int(key.get((b, t), -1)) for b, t in zip(aug["base_lesion_id"], aug["timepoint"])]
    unmatched = int((aug["orig_row"] < 0).sum())
    aug["row"] = np.arange(len(aug))
    report.update({"augmented_visits": int(len(aug)), "augmented_lesions": int(aug["lesion_id"].nunique()),
                   "augmented_bases": int(aug["base_lesion_id"].nunique()),
                   "augmented_visits_without_original": unmatched})
    aug.to_pickle(out / "aug_visits.pkl")
    np.save(out / "aug_panderm.npy", aug_emb.astype(np.float32))
    with open(out / "build_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: report[k] for k in ("augmented_visits", "augmented_lesions", "augmented_bases",
                                             "augmented_visits_without_original")}), flush=True)
    return report


# -----------------------------------------------------------------------------
# Load
# -----------------------------------------------------------------------------

class CVData:
    """Everything a run needs, as numpy arrays aligned with visits.pkl / aug_visits.pkl."""

    def __init__(self, cache: Path, extra_features: Optional[Dict[str, Path]] = None):
        cache = Path(cache)
        self.cache = cache
        self.report = json.load(open(cache / "build_report.json", encoding="utf-8"))
        self.visits = pd.read_pickle(cache / "visits.pkl")
        self.lesions = pd.read_pickle(cache / "lesions.pkl")
        self.aug = pd.read_pickle(cache / "aug_visits.pkl")
        self.metadata_cols: List[str] = list(self.report["metadata_cols"])
        self.location_cols = [c for c in self.metadata_cols if c.startswith("loc_")]
        self.participant_cols = [c for c in self.metadata_cols if not c.startswith("loc_")]
        n_v, n_a = len(self.visits), len(self.aug)
        # visit-level feature groups: (original visits, augmented visits)
        self.groups: Dict[str, np.ndarray] = {}
        self.groups["panderm"] = np.concatenate([np.load(cache / "panderm.npy"), np.load(cache / "aug_panderm.npy")])
        self.groups["concepts"] = np.concatenate([
            self.visits[CONCEPT_COLS].to_numpy(np.float32), self.aug[CONCEPT_COLS].to_numpy(np.float32)])
        meta = self.visits[self.metadata_cols].to_numpy(np.float32)
        orig_row = self.aug["orig_row"].to_numpy()
        meta_aug = meta[np.clip(orig_row, 0, None)]
        meta_aug[orig_row < 0] = np.nan
        self.groups["meta_all"] = np.concatenate([meta, meta_aug])
        self.n_orig_visits, self.n_aug_visits = n_v, n_a
        self.image_keys = np.concatenate([self.visits["image_key"].to_numpy(), self.aug["image_key"].to_numpy()])
        for name, path in (extra_features or {}).items():
            self.add_keyed_features(name, Path(path))
        self._index_lesions()

    def add_keyed_features(self, name: str, path: Path) -> None:
        """Attach features stored per image (npz with arrays keys/X, or a pickled DataFrame with image_key)."""
        if path.suffix == ".npz":
            z = np.load(path, allow_pickle=True)
            keys, X = z["keys"], z["X"].astype(np.float32)
        else:
            t = pd.read_pickle(path)
            keys = t["image_key"].to_numpy()
            X = t.drop(columns=["image_key"]).to_numpy(np.float32)
        pos = pd.Series(np.arange(len(keys)), index=pd.Index(keys).map(image_key))
        pos = pos[~pos.index.duplicated()]
        idx = pos.reindex(self.image_keys).to_numpy()
        missing = np.isnan(idx)
        out = np.full((len(self.image_keys), X.shape[1]), np.nan, dtype=np.float32)
        out[~missing] = X[idx[~missing].astype(int)]
        if missing.any():
            print(f"  feature group {name}: {int(missing.sum())} of {len(missing)} visits without values", flush=True)
        self.groups[name] = out

    def _index_lesions(self) -> None:
        v = self.visits
        lid_to_idx = {l: i for i, l in enumerate(self.lesions["lesion_id"])}
        n = len(self.lesions)
        seq = np.full((n, MAX_VISITS), -1, dtype=np.int64)
        lens = np.zeros(n, dtype=np.int64)
        for lid, rows in v.groupby("lesion_id", sort=False)["row"]:
            i = lid_to_idx[lid]
            r = rows.to_numpy()  # visits.pkl is sorted chronologically within lesion
            seq[i, : len(r)] = r
            lens[i] = len(r)
        assert (lens == self.lesions["n_visits"].to_numpy()).all()
        self.seq, self.seq_len = seq, lens
        # augmented lesions -> sequences of augmented visit rows (offset by n_orig_visits)
        a = self.aug
        aug_ids = sorted(a["lesion_id"].unique())
        aseq = np.full((len(aug_ids), MAX_VISITS), -1, dtype=np.int64)
        alen = np.zeros(len(aug_ids), dtype=np.int64)
        abase = []
        for j, (lid, gg) in enumerate(a.groupby("lesion_id", sort=True)):
            r = gg.sort_values("timepoint")["row"].to_numpy() + self.n_orig_visits
            aseq[j, : len(r)] = r[:MAX_VISITS]
            alen[j] = min(len(r), MAX_VISITS)
            abase.append(gg["base_lesion_id"].iloc[0])
        self.aug_ids, self.aug_seq, self.aug_len = aug_ids, aseq, alen
        self.aug_base = np.asarray(abase)
        self.aug_participant = a.groupby("lesion_id", sort=True)["Participant_Number"].first().astype(str).to_numpy()


def cut_lengths(lesions: pd.DataFrame, cut: str) -> np.ndarray:
    """Sequence length of every lesion (rows of lesions.pkl) after a cut.

    none             all visits
    first_high_risk  positives end at their first high-risk visit; each negative is cut to a length
                     drawn (fixed per lesion) from the positives' cut lengths, capped at its own length
    last_dermoscopy  visits after the lesion's last dermoscopy-linked visit are dropped
    """
    n = lesions["n_visits"].to_numpy().astype(np.int64).copy()
    if cut == "none":
        return n
    if cut == "first_high_risk":
        full = n.copy()
        pos = lesions["target"].to_numpy() == 1
        n[pos] = lesions["pos_first_high_risk"].to_numpy()[pos] + 1
        dist = np.sort(n[pos])
        lids = lesions["lesion_id"].to_numpy()
        for i in np.flatnonzero(~pos):
            rng = np.random.RandomState(stable_seed(lids[i], "cut_first_high_risk"))
            n[i] = min(int(rng.choice(dist)), int(full[i]))
        return n
    if cut == "last_dermoscopy":
        d = lesions["pos_last_dermoscopy"].to_numpy()
        n[d >= 0] = d[d >= 0] + 1
        return n
    raise ValueError(cut)


# -----------------------------------------------------------------------------
# Folds
# -----------------------------------------------------------------------------

def make_folds(lesions: pd.DataFrame, n_splits: int = 5, n_repeats: int = 3, seed: int = 2026,
               inner_fraction: float = 0.2) -> Dict[str, object]:
    from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

    part = lesions.groupby("participant").agg(has_pos=("target", "max"), cohort=("cohort", "first")).reset_index()
    strata = (part["has_pos"].astype(int) * 2 + (part["cohort"].astype(str).str.lower().str.startswith("high"))
              .astype(int)).to_numpy()
    pids = part["participant"].to_numpy()
    out = {"n_splits": n_splits, "n_repeats": n_repeats, "seed": seed, "inner_fraction": inner_fraction,
           "strata": "has_high_risk_lesion x cohort", "folds": []}
    for r in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        for k, (tr, te) in enumerate(skf.split(pids, strata)):
            sss = StratifiedShuffleSplit(n_splits=1, test_size=inner_fraction, random_state=seed + 1000 * (r + 1) + k)
            itr, iva = next(sss.split(pids[tr], strata[tr]))
            fold = {
                "repeat": r, "fold": k,
                "train": sorted(map(str, pids[tr][itr])),
                "val": sorted(map(str, pids[tr][iva])),
                "test": sorted(map(str, pids[te])),
            }
            for name in ("train", "val", "test"):
                sub = lesions[lesions["participant"].isin(fold[name])]
                fold[f"n_{name}_lesions"] = int(len(sub))
                fold[f"n_{name}_positives"] = int(sub["target"].sum())
                fold[f"n_{name}_positive_participants"] = int(sub.loc[sub["target"] == 1, "participant"].nunique())
            out["folds"].append(fold)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--initial-csv", required=True)
    b.add_argument("--final-csv", required=True)
    b.add_argument("--out", required=True)
    f = sub.add_parser("folds")
    f.add_argument("--cache", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--n-splits", type=int, default=5)
    f.add_argument("--n-repeats", type=int, default=3)
    f.add_argument("--seed", type=int, default=2026)
    f.add_argument("--inner-fraction", type=float, default=0.2)
    args = ap.parse_args()
    if args.cmd == "build":
        build_cache(Path(args.initial_csv), Path(args.final_csv), Path(args.out))
    else:
        les = pd.read_pickle(Path(args.cache) / "lesions.pkl")
        folds = make_folds(les, args.n_splits, args.n_repeats, args.seed, args.inner_fraction)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(folds, fh, indent=1)
        t = pd.DataFrame([{k: v for k, v in fo.items() if not isinstance(v, list)} for fo in folds["folds"]])
        print(t.to_string(index=False))


if __name__ == "__main__":
    main()
