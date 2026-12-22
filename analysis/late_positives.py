"""Positives first examined at a later visit (Table 19).

A positive's first high-risk visit is its first visit whose recorded diagnosis is high-risk. 237 of the 242
high-risk visits of positives have a linked dermoscopic image (the other 5 are melanoma rows without one).
All 77 positives that are high-risk at their first visit had a dermoscopic image at that visit; none of the
other 21 ("late" positives) had one at their first visit. For the late positives the first-visit model is
therefore a prospective test: the lesion had not yet been examined dermoscopically.

Compares, on all positives, the 77 early and the 21 late ones (always against all negatives):
  first visit only, the first-high-risk visit only, and the sequence up to that visit (first-high-risk cut).
Scores are ranks averaged over the 3 repeats; intervals and paired differences use the participant bootstrap.
"""
import collections, glob, os, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

W = os.environ.get("TBP_WORK", ".")  # working folder with cv_cache/ and cv_runs/ (see README)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cv"))
from cv_metrics import ParticipantBootstrap  # noqa: E402

les = pd.read_pickle(W + "/cv_cache/lesions.pkl")
y = les["target"].to_numpy()
first_hr = les["pos_first_high_risk"].to_numpy()
out = Path(W + "/cv_runs/late_positives")
out.mkdir(exist_ok=True)


def oof(cfg, exp):
    runs = collections.defaultdict(list)
    for f in glob.glob(f"{W}/cv_runs/{cfg}/{exp}/r*_f*_s*/predictions.npz"):
        r = f.split("/")[-2]
        runs[(r.split("_")[0], r.split("_")[1])].append(dict(np.load(f)))
    reps = collections.defaultdict(lambda: np.full(len(y), np.nan))
    for (r, k), zs in runs.items():
        reps[r][zs[0]["test_idx"]] = np.mean([z["test_p"] for z in zs], axis=0)
    ps = [p for p in reps.values() if np.isfinite(p).all()]
    if len(ps) < 3:
        print(f"skip {cfg}/{exp}: {len(ps)} complete repeats")
        return None
    return np.mean([pd.Series(p).rank().to_numpy() / len(p) for p in ps], axis=0)


F, N, B = "all_weighted__first_high_risk", "all_weighted__none", "baselines__first_high_risk"
models = {
    "first visit (uncut run)": (N, "single_first_emb_concepts"),
    "first visit (cut run)": (F, "single_first_emb_concepts"),
    "first-high-risk visit only": (F, "single_last_emb_concepts"),
    "GRU up to first high-risk visit": (F, "longitudinal_no_metadata"),
    "GRU embeddings up to first high-risk visit": (F, "longitudinal_embeddings_only"),
    "max pool up to first high-risk visit": (F, "max_pool_emb_concepts"),
    "GRU concepts up to first high-risk visit": (F, "longitudinal_concepts_only"),
    "GRU all visits (uncut)": (N, "longitudinal_no_metadata"),
    "max pool all visits (uncut)": (N, "max_pool_emb_concepts"),
    "LR first visit (cut)": (B, "lr_first_emb_concepts"),
    "LR max up to first high-risk visit": (B, "lr_max_emb_concepts"),
}
P = {k: oof(*v) for k, v in models.items()}
P = {k: v for k, v in P.items() if v is not None}
bs = ParticipantBootstrap(les["participant"].astype(str).to_numpy(), n_boot=1000)
neg = y == 0
masks = {"all positives": np.ones(len(y), bool),
         "early positives (examined at visit 1)": ((y == 1) & (first_hr == 0)) | neg,
         "late positives (examined later)": ((y == 1) & (first_hr > 0)) | neg}
rows, diffs = [], []
for mname, m in masks.items():
    for k, p in P.items():
        b = bs.auroc(y, p, m)
        rows.append({"subset": mname, "positives": int(y[m].sum()), "model": k,
                     "auroc": roc_auc_score(y[m], p[m]),
                     "ci_low": np.nanpercentile(b, 2.5), "ci_high": np.nanpercentile(b, 97.5)})
    for a, c in (("GRU up to first high-risk visit", "first visit (cut run)"),
                 ("first-high-risk visit only", "first visit (cut run)"),
                 ("GRU up to first high-risk visit", "first-high-risk visit only"),
                 ("max pool up to first high-risk visit", "first-high-risk visit only"),
                 ("max pool up to first high-risk visit", "first visit (cut run)"),
                 ("LR max up to first high-risk visit", "LR first visit (cut)"),
                 ("GRU all visits (uncut)", "GRU up to first high-risk visit")):
        if a in P and c in P:
            d = bs.auroc(y, P[a], m) - bs.auroc(y, P[c], m)
            diffs.append({"subset": mname, "positives": int(y[m].sum()), "a": a, "b": c,
                          "diff": roc_auc_score(y[m], P[a][m]) - roc_auc_score(y[m], P[c][m]),
                          "ci_low": np.nanpercentile(d, 2.5), "ci_high": np.nanpercentile(d, 97.5),
                          "bootstrap_p": 2 * min(np.mean(d <= 0), np.mean(d >= 0))})
late = les[(y == 1) & (first_hr > 0)]
pd.DataFrame({"lesion_id": late["lesion_id"], "participant": late["participant"], "n_visits": late["n_visits"],
              "first_high_risk_visit": late["pos_first_high_risk"] + 1}).to_csv(out / "late_positives.csv", index=False)
r, d = pd.DataFrame(rows), pd.DataFrame(diffs)
r.to_csv(out / "subset_auroc.csv", index=False)
d.to_csv(out / "subset_differences.csv", index=False)
pd.set_option("display.width", 200)
print(r.round(3).to_string(index=False))
print()
print(d.round(3).to_string(index=False))
print()
print("late positives: visits before the first high-risk visit",
      collections.Counter((late["pos_first_high_risk"]).tolist()))
v = pd.read_pickle(W + "/cv_cache/visits.pkl")
first = v[v.lesion_id.isin(set(les.loc[y == 1, "lesion_id"]))].sort_values(["lesion_id", "visit_number"]).groupby("lesion_id").first()
first = first.assign(late=first.index.isin(set(late["lesion_id"])))
print(pd.crosstab(first.late, first.has_corresponding_dermoscopy.astype(bool), rownames=["late positive"],
                  colnames=["dermoscopy at visit 1"]).to_string())
