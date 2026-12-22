#!/usr/bin/env python3
"""Why do metadata-only models score below chance on the test folds? A permutation null (CPU).

Per lesion: the participant fields (the participant's mean over all of their visits) and the lesion
location fields (mean over the lesion's visits). Logistic regression and gradient boosting are fitted on
the same participant folds as run_cv.py, with hyperparameters chosen on the inner validation part.

Real: the features as they are. Null: each participant gets the participant fields of another participant
(one random permutation of participants) and the location fields are permuted over lesions, so the
features carry no information about the labels while the fold design, the class balance and the discrete
structure of the fields stay the same. If the real test AUROC lies inside the null distribution and that
distribution sits below 0.5, the below-chance scores come from the fold design (held-out participants take
their positives out of the training data), not from metadata that predicts the opposite way.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from cv_data import CVData
from cv_metrics import auroc

C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
GBM_STAGES = range(10, 201, 10)


def lesion_tables(data: CVData):
    """Participant fields (per participant) and location fields (per lesion), raw with NaN."""
    v = data.visits
    meta = data.groups["meta_all"][: data.n_orig_visits]
    pcols = [data.metadata_cols.index(c) for c in data.participant_cols]
    lcols = [data.metadata_cols.index(c) for c in data.location_cols]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns of a participant stay NaN
        part_tab = pd.DataFrame(meta[:, pcols]).groupby(v["Participant_Number"].astype(str).to_numpy()).mean()
        loc_tab = pd.DataFrame(meta[:, lcols]).groupby(v["lesion_id"].to_numpy()).mean()
    return part_tab, loc_tab


def standardize_fold(X: np.ndarray, tr: np.ndarray) -> np.ndarray:
    med = np.nanmedian(X[tr], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X = np.where(np.isfinite(X), X, med)
    mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0)
    return (X - mu) / np.where(sd > 1e-8, sd, 1.0)


def fit_predict(kind: str, X: np.ndarray, y: np.ndarray, idx: dict) -> tuple:
    Xtr, Xva, Xte = X[idx["train"]], X[idx["val"]], X[idx["test"]]
    ytr, yva = y[idx["train"]], y[idx["val"]]
    best = (-np.inf, None)
    if kind == "lr":
        m = LogisticRegression(class_weight="balanced", max_iter=1000, warm_start=True)
        for c in C_GRID:
            m.set_params(C=c).fit(Xtr, ytr)
            s = auroc(yva, m.predict_proba(Xva)[:, 1])
            if s > best[0]:
                best = (s, m.predict_proba(Xte)[:, 1])
    else:
        m = HistGradientBoostingClassifier(learning_rate=0.1, max_leaf_nodes=8, max_iter=max(GBM_STAGES),
                                           min_samples_leaf=50, l2_regularization=1.0, class_weight="balanced",
                                           early_stopping=False, random_state=0).fit(Xtr, ytr)
        stages = set(GBM_STAGES)
        val = {i: p[:, 1] for i, p in enumerate(m.staged_predict_proba(Xva), start=1) if i in stages}
        n_best = max(sorted(val), key=lambda i: (auroc(yva, val[i]), -i))
        test = [p[:, 1] for i, p in enumerate(m.staged_predict_proba(Xte), start=1) if i == n_best][0]
        best = (auroc(yva, val[n_best]), test)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-null", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    data = CVData(Path(args.cache))
    les = data.lesions
    y = les["target"].to_numpy().astype(int)
    part = les["participant"].astype(str).to_numpy()
    part_tab, loc_tab = lesion_tables(data)
    participants = part_tab.index.to_numpy()
    P = part_tab.to_numpy(np.float64)
    L = loc_tab.reindex(les["lesion_id"].to_numpy()).to_numpy(np.float64)
    p_row = pd.Index(participants).get_indexer(part)
    assert (p_row >= 0).all()
    folds = json.load(open(args.folds, encoding="utf-8"))["folds"]
    idxs = [{s: np.flatnonzero(np.isin(part, fold[s])) for s in ("train", "val", "test")} for fold in folds]
    rng = np.random.RandomState(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for b in range(args.n_null + 1):  # b = 0: real features
        if b == 0:
            X = np.concatenate([P[p_row], L], axis=1)
        else:
            perm_p, perm_l = rng.permutation(len(participants)), rng.permutation(len(les))
            X = np.concatenate([P[perm_p][p_row], L[perm_l]], axis=1)
        t0 = time.time()
        for kind in ("lr", "gbm"):
            oof = {}
            for fold, idx in zip(folds, idxs):
                Xs = standardize_fold(X, idx["train"])
                val_auc, p_test = fit_predict(kind, Xs, y, idx)
                rows.append({"null": b, "model": kind, "repeat": fold["repeat"], "fold": fold["fold"],
                             "val_auroc": val_auc, "test_auroc": auroc(y[idx["test"]], p_test)})
                oof.setdefault(fold["repeat"], np.full(len(y), np.nan))[idx["test"]] = p_test
            oof_auc = float(np.mean([auroc(y[np.isfinite(o)], o[np.isfinite(o)]) for o in oof.values()]))
            fm = np.mean([r["test_auroc"] for r in rows if r["null"] == b and r["model"] == kind])
            rows.append({"null": b, "model": kind, "repeat": -1, "fold": -1, "val_auroc": np.nan,
                         "test_auroc": oof_auc})
            print(f"{'real' if b == 0 else f'null {b:2d}'} {kind:3s} fold-mean test {fm:.3f}  OOF {oof_auc:.3f} "
                  f"({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "metadata_null_runs.csv", index=False)
    summary = {}
    for kind in ("lr", "gbm"):
        d = df[(df.model == kind) & (df.repeat >= 0)].groupby("null").test_auroc.mean()
        o = df[(df.model == kind) & (df.repeat < 0)].set_index("null").test_auroc
        null_fm, null_oof = d.drop(0).to_numpy(), o.drop(0).to_numpy()
        summary[kind] = {
            "real_fold_mean_test_auroc": float(d[0]), "real_oof_auroc": float(o[0]),
            "null_fold_mean": {"mean": float(null_fm.mean()), "q025": float(np.quantile(null_fm, 0.025)),
                               "q975": float(np.quantile(null_fm, 0.975))},
            "null_oof": {"mean": float(null_oof.mean()), "q025": float(np.quantile(null_oof, 0.025)),
                         "q975": float(np.quantile(null_oof, 0.975))},
            "share_null_fold_mean_at_or_below_real": float((null_fm <= d[0]).mean()),
            "n_null": int(len(null_fm))}
    with open(out / "metadata_null_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
