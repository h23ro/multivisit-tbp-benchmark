"""Multi-visit gain with and without the positives whose last tile changed sharply.

Needs cv_runs/change_scores/all_change_scores.csv from change_scores.py.
"""
import glob, collections, os, sys, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
W = os.environ.get("TBP_WORK", ".")  # working folder with cv_cache/ and cv_runs/ (see README)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cv"))
from cv_metrics import ParticipantBootstrap
les = pd.read_pickle(W + "/cv_cache/lesions.pkl"); y = les["target"].to_numpy()
ch = pd.read_csv(W + "/cv_runs/change_scores/all_change_scores.csv").set_index("lesion_id").reindex(les["lesion_id"])
neg_cos = ch.loc[y == 0, "last_step_cos"]
out = Path(W + "/cv_runs/gain_by_change"); out.mkdir(exist_ok=True)
def oof(cfg, exp):
    runs = collections.defaultdict(list)
    for f in glob.glob(f"{W}/cv_runs/{cfg}/{exp}/r*_f*_s*/predictions.npz"):
        r = f.split("/")[-2]; runs[(r.split("_")[0], r.split("_")[1])].append(dict(np.load(f)))
    reps = collections.defaultdict(lambda: np.full(len(y), np.nan))
    for (r, k), zs in runs.items():
        reps[r][zs[0]["test_idx"]] = np.mean([z["test_p"] for z in zs], axis=0)
    ps = [p for p in reps.values() if np.isfinite(p).all()]
    return np.mean([pd.Series(p).rank().to_numpy() / len(p) for p in ps], axis=0) if ps else None  # repeat-averaged ranks
bs = ParticipantBootstrap(les["participant"].astype(str).to_numpy(), n_boot=1000)
models = {"single_first_emb_concepts": ("all_weighted__none", "single_first_emb_concepts"),
          "max_pool_emb_concepts": ("all_weighted__none", "max_pool_emb_concepts"),
          "longitudinal_no_metadata": ("all_weighted__none", "longitudinal_no_metadata"),
          "longitudinal_concepts_only": ("all_weighted__none", "longitudinal_concepts_only"),
          "single_first_concepts": ("all_weighted__none", "single_first_concepts"),
          "lr_first_emb_concepts": ("baselines__none", "lr_first_emb_concepts"),
          "lr_max_emb_concepts": ("baselines__none", "lr_max_emb_concepts")}
P = {k: oof(*v) for k, v in models.items()}
P = {k: v for k, v in P.items() if v is not None}
rows, diffs = [], []
for q in (0.01, 0.05):
    changed = (y == 1) & (ch["last_step_cos"].to_numpy() < np.quantile(neg_cos, q))
    masks = {"all positives": np.ones(len(y), bool), f"changed positives (q{q})": changed | (y == 0),
             f"other positives (q{q})": (~changed & (y == 1)) | (y == 0)}
    for mname, m in masks.items():
        if q == 0.05 and mname == "all positives": continue
        for k, p in P.items():
            b = bs.auroc(y, p, m)
            rows.append({"subset": mname, "positives": int(y[m].sum()), "model": k, "auroc": roc_auc_score(y[m], p[m]),
                         "ci_low": np.nanpercentile(b, 2.5), "ci_high": np.nanpercentile(b, 97.5)})
        for a, c in (("max_pool_emb_concepts", "single_first_emb_concepts"), ("longitudinal_no_metadata", "single_first_emb_concepts"),
                     ("lr_max_emb_concepts", "lr_first_emb_concepts"), ("longitudinal_concepts_only", "single_first_concepts")):
            if a in P and c in P:
                d = bs.auroc(y, P[a], m) - bs.auroc(y, P[c], m)
                diffs.append({"subset": mname, "positives": int(y[m].sum()), "a": a, "b": c,
                              "diff": roc_auc_score(y[m], P[a][m]) - roc_auc_score(y[m], P[c][m]),
                              "ci_low": np.nanpercentile(d, 2.5), "ci_high": np.nanpercentile(d, 97.5),
                              "bootstrap_p": 2 * min(np.mean(d <= 0), np.mean(d >= 0))})
r, d = pd.DataFrame(rows), pd.DataFrame(diffs)
r.to_csv(out / "subset_auroc.csv", index=False); d.to_csv(out / "subset_differences.csv", index=False)
print(d.round(3).to_string(index=False))
print(r[r.model.isin(["single_first_emb_concepts", "max_pool_emb_concepts"])].round(3).to_string(index=False))
