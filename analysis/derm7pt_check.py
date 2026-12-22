"""Agreement of the zero-shot DermLIP concept scores with the expert labels of Derm7pt.

Derm7pt has one dermoscopic and one clinical image per case, and expert labels of the seven-point checklist
criteria (assigned on dermoscopy). The concept scores were computed earlier with the same procedure as the UQ
scores of the paper (features/compute_concept_scores.py, prompts v1, OpenAI-CLIP normalization). Here each
score is compared with the label "structure present" (label value other than 'absent'): AUROC with a 95% case
bootstrap interval, on the dermoscopic and on the clinical images. Controls: whether the named score is the best
of the seven scores for its label, and how the scores of random-word and everyday-object prompts compare.
Images are matched by their last two path components (folder/file, as listed in meta.csv).
Reads only; writes to cv_runs/derm7pt_check.
"""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

W = Path(os.environ.get("TBP_WORK", "."))  # working folder (see README)
S = W / "features/dermlip_scores/derm7pt"
META = Path(os.environ.get("DERM7PT_META", W / "data/derm7pt/meta/meta.csv"))
OUT = W / "cv_runs/derm7pt_check"; OUT.mkdir(parents=True, exist_ok=True)
CONCEPTS = ["pigment network", "blue whitish veil", "vascular structures", "pigmentation", "streaks",
            "dots and globules", "regression structure"]
LABELS = ["pigment_network", "blue_whitish_veil", "vascular_structures", "pigmentation", "streaks",
          "dots_and_globules", "regression_structures"]
B, rng = 2000, np.random.default_rng(0)


def short(path):
    """folder/file, lower case: the form of the image paths in meta.csv."""
    return "/".join(str(path).replace("\\", "/").lower().split("/")[-2:])


def load(name):
    z = np.load(S / f"{name}__openai.npz", allow_pickle=True)
    keys = [short(k) for k in z["keys"]]
    assert len(set(keys)) == len(keys), f"{name}: image keys not unique by folder/file"
    return dict(zip(keys, z["X"].astype(np.float64)))


meta = pd.read_csv(META)
y = np.stack([(meta[c].astype(str).str.strip() != "absent").to_numpy() for c in LABELS], axis=1).astype(int)
sets = {n: load(n) for n in ["concepts_v1", "concepts_v2"] + [f"prompts_{k}_{i}" for k in ("random", "nonderm") for i in range(5)]}


def matrix(name, kind):
    d = sets[name]
    keys = [short(p) for p in meta[kind]]
    miss = [k for k in keys if k not in d]
    assert not miss, (name, kind, len(miss), miss[:3])
    return np.stack([d[k] for k in keys])


def auc(yv, s):
    return roc_auc_score(yv, s)


rows, summary = [], {"cases": int(len(meta)), "bootstrap": B}
boot_idx = [rng.integers(0, len(meta), len(meta)) for _ in range(B)]
for kind in ("derm", "clinic"):
    X = matrix("concepts_v1", kind)
    X2 = matrix("concepts_v2", kind)
    ctrl = np.concatenate([matrix(f"prompts_{k}_{i}", kind) for k in ("random", "nonderm") for i in range(5)], axis=1)
    n_rand = 35
    full = np.array([[auc(y[:, i], X[:, j]) for j in range(7)] for i in range(7)])  # label i, score j
    for i, c in enumerate(CONCEPTS):
        a = full[i, i]
        bs = []
        for idx in boot_idx:
            yy = y[idx, i]
            if 0 < yy.sum() < len(yy):
                bs.append(auc(yy, X[idx, i]))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        disc = np.array([max(v, 1 - v) for v in (auc(y[:, i], ctrl[:, j]) for j in range(ctrl.shape[1]))])
        rows.append({
            "images": kind, "concept": c, "present": int(y[:, i].sum()), "absent": int((1 - y[:, i]).sum()),
            "auroc": round(a, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3),
            "best_of_7": bool(a >= full[i].max() - 1e-12), "rank_of_7": int((full[i] > a + 1e-12).sum() + 1),
            "best_other": CONCEPTS[int(np.argmax(np.where(np.arange(7) == i, -1, full[i])))],
            "best_other_auroc": round(float(np.max(np.delete(full[i], i))), 3),
            "random_words_median": round(float(np.median(disc[:n_rand])), 3),
            "random_words_max": round(float(disc[:n_rand].max()), 3),
            "everyday_median": round(float(np.median(disc[n_rand:])), 3),
            "everyday_max": round(float(disc[n_rand:].max()), 3),
            "controls_at_least_named": int((disc >= a).sum()),
            "share_score_eq_1": round(float((X[:, i] >= 1.0).mean()), 3),
            "distinct_values": int(len(np.unique(X[:, i]))),
            "auroc_v2": round(auc(y[:, i], X2[:, i]), 3),
        })
    summary[f"matrix_{kind}"] = full.round(3).tolist()

df = pd.DataFrame(rows)
df.to_csv(OUT / "derm7pt_concept_auroc.csv", index=False)
json.dump(summary, open(OUT / "derm7pt_summary.json", "w"), indent=1)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(df.drop(columns=["auroc_v2"]).to_string(index=False))
print("streaks v2 (fixed prompts):", df.loc[df.concept == "streaks", ["images", "auroc", "auroc_v2"]].to_dict("records"))
for kind in ("derm", "clinic"):
    print(f"\nAUROC matrix ({kind}); rows = label, columns = score")
    print(pd.DataFrame(summary[f"matrix_{kind}"], index=CONCEPTS, columns=[c[:10] for c in CONCEPTS]).to_string())
print("\ndiagnoses:", meta["diagnosis"].value_counts().head(8).to_dict())
