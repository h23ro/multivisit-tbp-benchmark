"""Do the models mostly flag 'lesions a clinician examined'? AUROC of dermoscopy-linked vs default-benign negatives."""
import collections, glob, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
W = os.environ.get("TBP_WORK", ".")  # working folder with cv_cache/ and cv_runs/ (see README)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cv"))
from cv_metrics import ParticipantBootstrap
les = pd.read_pickle(W + "/cv_cache/lesions.pkl"); y = les["target"].to_numpy()
der = les["dermoscopy_linked"].astype(bool).to_numpy(); ver = les["verified_histopathology"].astype(bool).to_numpy()
def oof(cfg, exp):
    runs = collections.defaultdict(list)
    for f in glob.glob(f"{W}/cv_runs/{cfg}/{exp}/r*_f*_s*/predictions.npz"):
        r = f.split("/")[-2]; runs[(r.split("_")[0], r.split("_")[1])].append(dict(np.load(f)))
    reps = collections.defaultdict(lambda: np.full(len(y), np.nan))
    for (r, k), zs in runs.items():
        reps[r][zs[0]["test_idx"]] = np.mean([z["test_p"] for z in zs], axis=0)
    ps = [p for p in reps.values() if np.isfinite(p).all()]
    return np.mean([pd.Series(p).rank().to_numpy() / len(p) for p in ps], axis=0)
bs = ParticipantBootstrap(les["participant"].astype(str).to_numpy(), n_boot=1000)
neg = y == 0
lab = np.where(der, 1, 0)  # within negatives: examined (dermoscopy-linked) = 1, default benign = 0
rows = []
for cfg, e in [("all_weighted__none", "max_pool_embeddings_only"), ("all_weighted__none", "single_first_embeddings_only"),
               ("all_weighted__none", "longitudinal_concepts_only"), ("all_weighted__none", "single_first_concepts"),
               ("baselines__none", "lr_max_emb_concepts")]:
    p = oof(cfg, e)
    b = bs.auroc(lab, p, neg)
    # verified (excised benign) negatives vs other dermoscopy-linked negatives
    m2 = neg & der
    b2 = bs.auroc(ver.astype(int), p, m2)
    rows.append({"model": e, "examined_vs_default_neg": roc_auc_score(lab[neg], p[neg]), "ci": f"[{np.nanpercentile(b, 2.5):.3f}, {np.nanpercentile(b, 97.5):.3f}]",
                 "excised_vs_other_examined_neg": roc_auc_score(ver[m2].astype(int), p[m2]), "ci2": f"[{np.nanpercentile(b2, 2.5):.3f}, {np.nanpercentile(b2, 97.5):.3f}]",
                 "pos_vs_excised_neg": roc_auc_score(np.r_[np.ones((y == 1).sum()), np.zeros((neg & ver).sum())], np.r_[p[y == 1], p[neg & ver]])})
out = pd.DataFrame(rows); Path(W + "/cv_runs/examined_vs_default").mkdir(parents=True, exist_ok=True)
out.to_csv(W + "/cv_runs/examined_vs_default/examined_vs_default.csv", index=False)
print(out.round(3).to_string(index=False))
