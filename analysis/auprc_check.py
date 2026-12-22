"""Why the pooled OOF AUPRC is lower than the mean per-fold AUPRC (selected model)."""
import collections, glob, os
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

W = os.environ.get("TBP_WORK", ".")  # working folder with cv_cache/ and cv_runs/ (see README)
les = pd.read_pickle(W + "/cv_cache/lesions.pkl"); y = les["target"].to_numpy().astype(int)
runs = collections.defaultdict(list)
for f in sorted(glob.glob(f"{W}/cv_runs/all_weighted__none/max_pool_embeddings_only/r*_f*_s*/predictions.npz")):
    rep, fold, _ = f.split("/")[-2].split("_")
    runs[(rep, fold)].append(dict(np.load(f)))
per = collections.defaultdict(list)
pooled = collections.defaultdict(lambda: np.full(len(y), np.nan))
pooled_rank = collections.defaultdict(lambda: np.full(len(y), np.nan))
for (rep, fold), zs in sorted(runs.items()):
    idx = zs[0]["test_idx"]; p = np.mean([z["test_p"] for z in zs], axis=0)
    per[rep].append((average_precision_score(y[idx], p), roc_auc_score(y[idx], p), y[idx].mean(), np.median(p), np.percentile(p, 99.9)))
    pooled[rep][idx] = p
    pooled_rank[rep][idx] = pd.Series(p).rank().to_numpy() / len(p)
for rep in sorted(per):
    a = np.array(per[rep])
    print(rep, "per-fold AUPRC", np.round(a[:, 0], 3), "mean", round(a[:, 0].mean(), 3),
          "| per-fold AUROC mean", round(a[:, 1].mean(), 3),
          "| pooled AUPRC", round(average_precision_score(y, pooled[rep]), 3),
          "| pooled AUPRC on within-fold ranks", round(average_precision_score(y, pooled_rank[rep]), 3))
    print("   fold prevalence", np.round(a[:, 2] * 1000, 2), "(per 1000); median score", np.round(a[:, 3], 4), "; 99.9th pct", np.round(a[:, 4], 3))
