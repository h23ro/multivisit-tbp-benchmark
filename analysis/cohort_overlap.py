"""Within-cohort AUROC of encoder-only models (possible overlap with the encoders' pretraining data).

PanDerm's TBP pretraining used MYM tiles (the general-population cohort of the UQ release); the high-risk
cohort (HOP) may not be in it. If pretraining exposure helps, PanDerm's lead over DINOv2 (no dermatology
pretraining) should be larger in the general cohort. Scores: out-of-fold seed ensembles, averaged over the
3 repeats as ranks. Intervals: participant bootstrap (the same 1,000 resamples for every model).
"""
import collections, glob, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

W = os.environ.get("TBP_WORK", ".")  # working folder with cv_cache/ and cv_runs/ (see README)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cv"))
from cv_metrics import ParticipantBootstrap

les = pd.read_pickle(W + "/cv_cache/lesions.pkl"); y = les["target"].to_numpy()
cohort = les["cohort"].astype(str).to_numpy()
out = Path(W + "/cv_runs/cohort_overlap"); out.mkdir(exist_ok=True)

def oof(cfg, exp):
    runs = collections.defaultdict(list)
    for f in glob.glob(f"{W}/cv_runs/{cfg}/{exp}/r*_f*_s*/predictions.npz"):
        r = f.split("/")[-2]; runs[(r.split("_")[0], r.split("_")[1])].append(dict(np.load(f)))
    reps = collections.defaultdict(lambda: np.full(len(y), np.nan))
    for (r, k), zs in runs.items():
        reps[r][zs[0]["test_idx"]] = np.mean([z["test_p"] for z in zs], axis=0)
    ps = [p for p in reps.values() if np.isfinite(p).all()]
    return (np.mean([pd.Series(p).rank().to_numpy() / len(p) for p in ps], axis=0), len(ps)) if ps else (None, 0)

MODELS = ["longitudinal_embeddings_only", "max_pool_embeddings_only", "single_first_embeddings_only",
          "longitudinal_dinov2_only", "max_pool_dinov2_only", "single_first_dinov2_only",
          "longitudinal_dermlip_only", "single_first_dermlip_only",
          "longitudinal_concepts_only", "max_pool_concepts_only", "single_first_concepts",
          "max_pool_emb_concepts"]
P = {}
for m in MODELS:
    p, n = oof("all_weighted__none", m)
    if p is not None: P[m] = p; print(f"{m}: {n} repeats")
bs = ParticipantBootstrap(les["participant"].astype(str).to_numpy(), n_boot=1000)
masks = {"all": np.ones(len(y), bool), "General": cohort == "General", "HighRisk": cohort == "HighRisk"}
B = {(m, c): bs.auroc(y, p, masks[c]) for m, p in P.items() for c in masks}
rows = []
for m, p in P.items():
    for c, mk in masks.items():
        b = B[(m, c)]
        rows.append({"model": m, "cohort": c, "positives": int(y[mk].sum()), "negatives": int((y[mk] == 0).sum()),
                     "auroc": roc_auc_score(y[mk], p[mk]), "ci_low": np.nanpercentile(b, 2.5), "ci_high": np.nanpercentile(b, 97.5)})
pd.DataFrame(rows).to_csv(out / "cohort_auroc.csv", index=False)
PAIRS = [("longitudinal_embeddings_only", "longitudinal_dinov2_only"), ("max_pool_embeddings_only", "max_pool_dinov2_only"),
         ("single_first_embeddings_only", "single_first_dinov2_only"), ("longitudinal_dermlip_only", "longitudinal_dinov2_only"),
         ("single_first_dermlip_only", "single_first_dinov2_only"), ("longitudinal_dinov2_only", "longitudinal_concepts_only")]
drows = []
for a, b in PAIRS:
    if a not in P or b not in P: continue
    d = {c: B[(a, c)] - B[(b, c)] for c in masks}
    for c, mk in masks.items():
        est = roc_auc_score(y[mk], P[a][mk]) - roc_auc_score(y[mk], P[b][mk])
        drows.append({"a": a, "b": b, "cohort": c, "diff": est, "ci_low": np.nanpercentile(d[c], 2.5),
                      "ci_high": np.nanpercentile(d[c], 97.5), "bootstrap_p": 2 * min(np.nanmean(d[c] <= 0), np.nanmean(d[c] >= 0))})
    dd = d["General"] - d["HighRisk"]
    est = (roc_auc_score(y[masks["General"]], P[a][masks["General"]]) - roc_auc_score(y[masks["General"]], P[b][masks["General"]])) - \
          (roc_auc_score(y[masks["HighRisk"]], P[a][masks["HighRisk"]]) - roc_auc_score(y[masks["HighRisk"]], P[b][masks["HighRisk"]]))
    drows.append({"a": a, "b": b, "cohort": "General minus HighRisk", "diff": est, "ci_low": np.nanpercentile(dd, 2.5),
                  "ci_high": np.nanpercentile(dd, 97.5), "bootstrap_p": 2 * min(np.nanmean(dd <= 0), np.nanmean(dd >= 0))})
d = pd.DataFrame(drows); d.to_csv(out / "cohort_differences.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False)); print(d.round(3).to_string(index=False))
