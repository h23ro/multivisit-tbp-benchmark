#!/usr/bin/env python3
"""Repeatability of the concept scores and embeddings. CPU only.

Per concept: one-way random-effects ICC(1,1), i.e. between-lesion against within-lesion variance, on the
probability and on the logit scale, with a 95% bootstrap interval over lesions (SDDI1) or participants (UQ).
Per representation (concept vector or embedding): mean cosine similarity of two images of the same lesion
and of two different lesions, and the share of images whose most similar other image shows the same lesion.

Data
  SDDI1  dermoscopic images, 116 lesions with about 5 images each over a short interval. lesion_id comes from
         the SDDI1 table of data_prep/build_sddi1_table.py.
  UQ     total-body photography tiles of the negative lesions with at least 2 visits (visits are months apart,
         so the within-lesion part also holds real change; most of these lesions are benign and stable).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cv_data import CONCEPT_COLS, CVData


def icc1(X: np.ndarray, g: np.ndarray) -> np.ndarray:
    """ICC(1,1) of every column of X for groups g (integer codes 0..k-1), unbalanced one-way ANOVA."""
    X = np.asarray(X, dtype=np.float64)
    k = int(g.max()) + 1
    n_i = np.bincount(g, minlength=k).astype(np.float64)
    keep = n_i > 0
    N = len(g)
    k_eff = int(keep.sum())
    sums = np.zeros((k, X.shape[1]))
    np.add.at(sums, g, X)
    means = sums / np.where(n_i > 0, n_i, 1.0)[:, None]
    grand = X.mean(axis=0)
    ssb = (n_i[keep, None] * (means[keep] - grand) ** 2).sum(axis=0)
    ssw = ((X - means[g]) ** 2).sum(axis=0)
    msb, msw = ssb / (k_eff - 1), ssw / (N - k_eff)
    n0 = (N - (n_i[keep] ** 2).sum() / N) / (k_eff - 1)
    return (msb - msw) / (msb + (n0 - 1) * msw)


def icc_with_ci(X: np.ndarray, lesion: np.ndarray, cluster: np.ndarray, n_boot: int, rng) -> tuple:
    """Point ICC per column and 95% percentile interval, resampling clusters (each drawn copy is new)."""
    les_codes, les = pd.factorize(pd.Series(lesion))
    clu_codes, clu = pd.factorize(pd.Series(cluster))
    point = icc1(X, les_codes)
    rows_of = pd.Series(np.arange(len(lesion))).groupby(clu_codes).apply(np.asarray).to_dict()
    boots = []
    for _ in range(n_boot):
        draw = rng.randint(0, len(clu), len(clu))
        idx, grp, offset = [], [], 0
        for c in draw:
            r = rows_of[c]
            lc = les_codes[r]
            u, inv = np.unique(lc, return_inverse=True)
            idx.append(r)
            grp.append(inv + offset)
            offset += len(u)
        boots.append(icc1(X[np.concatenate(idx)], np.concatenate(grp)))
    b = np.array(boots)
    return point, np.percentile(b, 2.5, axis=0), np.percentile(b, 97.5, axis=0)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def cosine_summary(X: np.ndarray, lesion: np.ndarray) -> dict:
    """Mean within-lesion and between-lesion cosine similarity; nearest-other-image same-lesion share."""
    Z = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    S = Z @ Z.T
    same = lesion[:, None] == lesion[None, :]
    off = ~np.eye(len(Z), dtype=bool)
    within = S[same & off]
    between = S[~same]
    S_nn = np.where(off, S, -np.inf)
    nn = S_nn.argmax(axis=1)
    return {"within_lesion_cosine": float(within.mean()), "between_lesion_cosine": float(between.mean()),
            "within_minus_between": float(within.mean() - between.mean()),
            "nearest_other_image_same_lesion": float((lesion[nn] == lesion).mean()), "n_images": int(len(Z)),
            "n_lesions": int(len(np.unique(lesion)))}


def basename(keys) -> np.ndarray:
    return np.array([Path(str(k).replace("\\", "/")).stem for k in keys])


def load_npz(path: Path) -> pd.DataFrame:
    z = np.load(path, allow_pickle=True)
    return pd.DataFrame(z["X"], index=basename(z["keys"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sddi1-table", required=True, help="SDDI1 table (data_prep/build_sddi1_table.py)")
    ap.add_argument("--sddi1-panderm", required=True, help="PanDerm embeddings (CSV with image_path, emb_*; features/extract_panderm_folder.py)")
    ap.add_argument("--sddi1-scores", required=True, help="folder with concepts_v1/v2 and dermlip_embedding npz")
    ap.add_argument("--uq-scores", required=True, help="the same for UQ (uq_all)")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--uq-nn-lesions", type=int, default=2000, help="UQ lesions sampled for the cosine summary")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    rng = np.random.RandomState(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    norm = "openai"

    # ---------------- SDDI1
    tab = pd.read_csv(args.sddi1_table, low_memory=False)
    tab = tab.set_index(tab["isic_id"].astype(str))
    reps = {"concepts_v1": load_npz(Path(args.sddi1_scores) / f"concepts_v1__{norm}.npz"),
            "concepts_v2": load_npz(Path(args.sddi1_scores) / f"concepts_v2__{norm}.npz"),
            "dermlip": load_npz(Path(args.sddi1_scores) / f"dermlip_embedding__{norm}.npz")}
    pd_new = pd.read_csv(args.sddi1_panderm)
    reps["panderm"] = pd.DataFrame(pd_new.filter(like="emb_").to_numpy(np.float32), index=basename(pd_new["image_path"]))
    ids = tab.index.to_numpy()
    for name, df in reps.items():
        missing = int((~pd.Index(ids).isin(df.index)).sum())
        if missing:
            raise SystemExit(f"SDDI1 {name}: {missing} of {len(ids)} images without features")
    lesion = tab["lesion_id"].astype(str).to_numpy()
    rows, cos = [], []
    for name in ("concepts_v1", "concepts_v2"):
        P = reps[name].loc[ids].to_numpy(np.float64)
        for scale, X in (("probability", P), ("logit", logit(P))):
            pt, lo, hi = icc_with_ci(X, lesion, lesion, args.n_boot, rng)
            for j, c in enumerate(CONCEPT_COLS):
                rows.append({"dataset": "SDDI1", "scores": name, "scale": scale, "concept": c, "icc": pt[j],
                             "ci_low": lo[j], "ci_high": hi[j], "mean": float(P[:, j].mean()),
                             "share_above_0.99": float((P[:, j] > 0.99).mean())})
    for name in ("concepts_v1", "concepts_v2", "panderm", "dermlip"):
        X = reps[name].loc[ids].to_numpy(np.float64)
        if name.startswith("concepts"):
            X = logit(X) - logit(X).mean(axis=0)  # centred logits: cosine of raw probabilities is near 1 for all
        cos.append({"dataset": "SDDI1", "representation": name, **cosine_summary(X, lesion)})
        if not name.startswith("concepts"):
            cos[-1]["median_dimension_icc"] = float(np.median(icc1(X, pd.factorize(pd.Series(lesion))[0])))
    print("SDDI1 done", flush=True)

    # ---------------- UQ tiles, negative lesions with >= 2 visits
    data = CVData(Path(args.cache), {"concepts_v2": Path(args.uq_scores) / f"concepts_v2__{norm}.npz",
                                     "dermlip": Path(args.uq_scores) / f"dermlip_embedding__{norm}.npz"})
    n = data.n_orig_visits
    v = data.visits
    les = data.lesions.set_index("lesion_id")
    neg_lesion = ~les["target"].astype(bool)
    keep = (v["lesion_id"].map(neg_lesion).fillna(False).to_numpy(bool)
            & (v["lesion_id"].map(v["lesion_id"].value_counts()).to_numpy() >= 2))
    lesion_u = v["lesion_id"].astype(str).to_numpy()[keep]
    part_u = v["Participant_Number"].astype(str).to_numpy()[keep]
    for name, grp in (("concepts_v1", "concepts"), ("concepts_v2", "concepts_v2")):
        P = data.groups[grp][:n][keep].astype(np.float64)
        for scale, X in (("probability", P), ("logit", logit(P))):
            pt, lo, hi = icc_with_ci(X, lesion_u, part_u, max(100, args.n_boot // 5), rng)
            for j, c in enumerate(CONCEPT_COLS):
                rows.append({"dataset": "UQ negatives", "scores": name, "scale": scale, "concept": c, "icc": pt[j],
                             "ci_low": lo[j], "ci_high": hi[j], "mean": float(P[:, j].mean()),
                             "share_above_0.99": float((P[:, j] > 0.99).mean())})
    print("UQ ICC done", flush=True)
    uniq = np.unique(lesion_u)
    pick = set(rng.choice(uniq, size=min(args.uq_nn_lesions, len(uniq)), replace=False))
    sub = np.array([l in pick for l in lesion_u])
    for name, grp in (("concepts_v1", "concepts"), ("concepts_v2", "concepts_v2"), ("panderm", "panderm"),
                      ("dermlip", "dermlip")):
        X = data.groups[grp][:n][keep][sub].astype(np.float64)
        if name.startswith("concepts"):
            X = logit(X) - logit(X).mean(axis=0)
        cos.append({"dataset": "UQ negatives (sample)", "representation": name, **cosine_summary(X, lesion_u[sub])})
        if not name.startswith("concepts"):
            cos[-1]["median_dimension_icc"] = float(np.median(icc1(X, pd.factorize(pd.Series(lesion_u[sub]))[0])))

    icc = pd.DataFrame(rows)
    icc.to_csv(out / "concept_icc.csv", index=False)
    cos = pd.DataFrame(cos)
    cos.to_csv(out / "representation_similarity.csv", index=False)
    info = {"sddi1_images": int(len(ids)), "sddi1_lesions": int(len(np.unique(lesion))),
            "uq_visits": int(keep.sum()), "uq_lesions": int(len(uniq)), "uq_participants": int(len(np.unique(part_u))),
            "n_boot_sddi1": args.n_boot, "n_boot_uq": max(100, args.n_boot // 5), "normalization": norm}
    with open(out / "repeatability_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    pd.set_option("display.width", 200)
    print(json.dumps(info))
    print(icc[icc.scale == "logit"].pivot_table(index="concept", columns=["dataset", "scores"], values="icc").round(3))
    print(cos.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
