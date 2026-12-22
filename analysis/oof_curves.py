"""Out-of-fold ROC and PR curves of the selected model (max pooling of the PanDerm embeddings; Fig. 4).

One curve per repeat of the 5x3 cross-validation: each repeat pools the test predictions of its five folds,
each fold's prediction being the mean of the three seeds. Writes oof_roc.png, oof_pr.png and oof_curves.json.
"""
import collections, glob, json, os
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

W = os.environ.get("TBP_WORK", ".")  # working folder with cv_cache/ and cv_runs/ (see README)
CFG, EXP = "all_weighted__none", "max_pool_embeddings_only"
out = Path(W + "/cv_runs/oof_curves"); out.mkdir(exist_ok=True)

les = pd.read_pickle(W + "/cv_cache/lesions.pkl")
y = les["target"].to_numpy().astype(int)
print(f"lesions {len(y)}, positives {y.sum()}, negatives {(y == 0).sum()}")

runs = collections.defaultdict(list)
for f in sorted(glob.glob(f"{W}/cv_runs/{CFG}/{EXP}/r*_f*_s*/predictions.npz")):
    rep, fold, _ = f.split("/")[-2].split("_")
    runs[(rep, fold)].append(dict(np.load(f)))
reps = collections.defaultdict(lambda: np.full(len(y), np.nan))
for (rep, fold), zs in sorted(runs.items()):
    idx = zs[0]["test_idx"]
    assert len(zs) == 3, (rep, fold, len(zs))
    assert all(np.array_equal(z["test_idx"], idx) for z in zs)
    assert np.isnan(reps[rep][idx]).all(), "a lesion is in two test folds"
    reps[rep][idx] = np.mean([z["test_p"] for z in zs], axis=0)
names = sorted(reps)
for r in names:
    assert np.isfinite(reps[r]).all(), f"{r}: lesions without a test prediction"

COLORS = ["#257de0", "#f47230", "#00b894"]  # default categorical slots 1-3 (validated on white)
INK, INK2, GRID, AXIS = "#222222", "#555555", "#e6e6e6", "#9c9c9c"
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 3, "ytick.major.size": 3, "savefig.dpi": 300,
})
SIZE = (3.4, 3.0)
prev = y.mean()
summary = {"model": EXP, "config": CFG, "positives": int(y.sum()), "negatives": int((y == 0).sum()),
           "prevalence": prev, "repeats": {}}

def style(ax):
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

# ROC
fig, ax = plt.subplots(figsize=SIZE)
ax.plot([0, 1], [0, 1], linestyle="--", color=AXIS, linewidth=0.8)
ax.text(0.66, 0.59, "chance", color=INK2, fontsize=7)
for i, r in enumerate(names):
    fpr, tpr, _ = roc_curve(y, reps[r])
    auc = roc_auc_score(y, reps[r])
    summary["repeats"][r] = {"auroc": auc, "auprc": average_precision_score(y, reps[r])}
    ax.plot(fpr, tpr, color=COLORS[i], linewidth=1.4, label=f"Repeat {i + 1} (AUROC {auc:.3f})")
ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
ax.set_xlabel("False positive rate (1 \u2212 specificity)")
ax.set_ylabel("True positive rate (sensitivity)")
style(ax)
ax.legend(loc="lower right", frameon=False, handlelength=1.6)
fig.tight_layout()
fig.savefig(out / "oof_roc.png")
plt.close(fig)

# PR, precision on a log axis: the prevalence is 0.0015
fig, ax = plt.subplots(figsize=SIZE)
for i, r in enumerate(names):
    prec, rec, _ = precision_recall_curve(y, reps[r])
    keep = rec > 0  # recall 0 means precision 0 or the conventional (0, 1) end point: off a log axis
    prec, rec = prec[keep], rec[keep]
    ap = summary["repeats"][r]["auprc"]
    ax.step(rec, prec, where="post", color=COLORS[i], linewidth=1.4, label=f"Repeat {i + 1} (AUPRC {ap:.3f})")
ax.axhline(prev, linestyle="--", color=AXIS, linewidth=0.8)
ax.text(0.02, prev * 1.18, f"prevalence {prev:.4f}", color=INK2, fontsize=7, ha="left", va="bottom")
ax.set_yscale("log")
ax.set_xlim(0, 1); ax.set_ylim(prev / 2, 1.05)
ax.set_yticks([0.001, 0.01, 0.1, 1]); ax.set_yticklabels(["0.001", "0.01", "0.1", "1"])
ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("Recall (sensitivity)")
ax.set_ylabel("Precision (log scale)")
style(ax)
ax.legend(loc="upper right", frameon=False, handlelength=1.6)
fig.tight_layout()
fig.savefig(out / "oof_pr.png")
plt.close(fig)

summary["mean_auroc"] = float(np.mean([v["auroc"] for v in summary["repeats"].values()]))
summary["mean_auprc"] = float(np.mean([v["auprc"] for v in summary["repeats"].values()]))
json.dump(summary, open(out / "oof_curves.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
