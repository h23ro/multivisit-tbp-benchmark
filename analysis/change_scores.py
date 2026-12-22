"""Change of the PanDerm embedding between consecutive visits of every lesion.

Per lesion: the cosine similarity of the embeddings of each pair of consecutive visits (minimum and last
step) and of the last visit with the mean of the earlier ones. Prints how well (1 - cosine) separates the
positives, and the positives whose last step is below the 1% and 5% quantiles of the negatives.
Writes cv_runs/change_scores/all_change_scores.csv (read by gain_by_change.py) and
positive_change_scores.csv (the positives, most changed first).
"""
import os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
W = os.environ.get("TBP_WORK", ".")  # working folder with cv_cache/ and cv_runs/ (see README)
v = pd.read_pickle(W + "/cv_cache/visits.pkl"); les = pd.read_pickle(W + "/cv_cache/lesions.pkl")
E = np.load(W + "/cv_cache/panderm.npy")
Z = E / np.linalg.norm(E, axis=1, keepdims=True)
v = v.assign(row=np.arange(len(v)))
rows = []
for lid, g in v.groupby("lesion_id", sort=False):
    g = g.sort_values("timepoint"); r = g["row"].to_numpy()
    cs = (Z[r[1:]] * Z[r[:-1]]).sum(1)          # consecutive-visit cosine
    last_vs_rest = float((Z[r[-1]] * Z[r[:-1]].mean(0)).sum() / np.linalg.norm(Z[r[:-1]].mean(0)))
    rows.append({"lesion_id": lid, "min_consecutive_cos": cs.min(), "argmin_step": int(cs.argmin()) + 1,
                 "last_step_cos": cs[-1], "last_vs_rest_cos": last_vs_rest, "n": len(r)})
d = pd.DataFrame(rows).merge(les[["lesion_id", "target", "participant", "pos_first_high_risk", "n_visits"]], on="lesion_id")
y = d.target.to_numpy()
for c in ["min_consecutive_cos", "last_step_cos", "last_vs_rest_cos"]:
    print(f"{c:22s} AUROC of (1 - cos) for positive status: {roc_auc_score(y, -d[c]):.3f}   "
          f"median pos {d.loc[y==1, c].median():.3f}  neg {d.loc[y==0, c].median():.3f}")
# within the same visit counts only
for n in (2, 3):
    m = d.n == n
    print(f"  n_visits={n}: AUROC last_step {roc_auc_score(y[m], -d.loc[m, 'last_step_cos']):.3f}")
neg_q = np.quantile(d.loc[y == 0, "last_step_cos"], [0.01, 0.05])
p = d[y == 1].sort_values("last_step_cos")
print("negatives' 1% / 5% quantiles of last-step cosine:", neg_q.round(3))
print("positives below the negatives' 1% quantile:", int((p.last_step_cos < neg_q[0]).sum()), " below 5%:", int((p.last_step_cos < neg_q[1]).sum()))
print(p.head(16)[["lesion_id", "participant", "n", "pos_first_high_risk", "last_step_cos", "min_consecutive_cos", "argmin_step"]].round(3).to_string(index=False))
out = Path(W + "/cv_runs/change_scores"); out.mkdir(parents=True, exist_ok=True)
p.to_csv(out / "positive_change_scores.csv", index=False)
d.to_csv(out / "all_change_scores.csv", index=False)
