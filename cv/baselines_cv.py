#!/usr/bin/env python3
"""Non-neural baselines on the same participant folds (CPU only).

Logistic regression and gradient boosting on per-lesion summaries of the visit sequence, trained on all
training negatives with balanced class weights (no subsampling, no augmentation). The output follows
run_cv.py's layout (<out>/<config>/<experiment>/r<r>_f<k>_s0/{metrics.json, predictions.npz}), so
analyze_cv.py reads these as experiments of the configuration folder baselines__<cut>.

Experiments (concept scores on the logit scale throughout)
  lr_max_emb_concepts      L2 logistic regression on the visit-wise maximum of embeddings + concept scores
  lr_first_emb_concepts    the same on the first visit only
  lr_max_embeddings_only   visit-wise maximum of the embeddings
  lr_mean_emb_concepts     visit average of embeddings + concept scores
  lr_mean_embeddings_only  visit average of the embeddings
  lr_mean_concepts         visit average of the 7 concept scores; standardized coefficients saved
  gbm_mean_concepts        histogram gradient boosting on the same 7 averages
  lr_concepts_summary      the 7 concept scores summarized by first, last, min, max, mean (35 values)
  gbm_concepts_summary     histogram gradient boosting on the same 35 summaries
Models with at most 64 inputs also save their standardized coefficients (regression) or nothing (boosting).
Hyperparameters are chosen per fold on the inner-validation AUROC: C for the regression; learning rate,
leaves and the number of boosting iterations (checked every 10, which is early stopping on the inner
validation part, as for the networks) for boosting. Features are standardized with training statistics.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from cv_data import CONCEPT_COLS, CVData, cut_lengths
from cv_metrics import auprc, auroc, evaluate_at, thresholds_from_validation

EXPERIMENTS = {
    "lr_max_emb_concepts": ("lr", ["emb_max", "con_max"]),
    "lr_first_emb_concepts": ("lr", ["emb_first", "con_first"]),
    "lr_max_embeddings_only": ("lr", ["emb_max"]),
    "lr_mean_emb_concepts": ("lr", ["emb_mean", "con_mean"]),
    "lr_mean_embeddings_only": ("lr", ["emb_mean"]),
    "lr_mean_concepts": ("lr", ["con_mean"]),
    "gbm_mean_concepts": ("gbm", ["con_mean"]),
    "lr_concepts_summary": ("lr", ["con_summary"]),
    "gbm_concepts_summary": ("gbm", ["con_summary"]),
}
SUMMARY_STATS = ["first", "last", "min", "max", "mean"]
FEATURE_NAMES = {"con_mean": list(CONCEPT_COLS), "con_max": [f"max {c}" for c in CONCEPT_COLS],
                 "con_first": [f"first {c}" for c in CONCEPT_COLS],
                 "con_summary": [f"{s} {c}" for s in SUMMARY_STATS for c in CONCEPT_COLS]}
# Trial runs chose the smallest C of 1e-3..1e-1 and then of 1e-5..1e-1, and the smallest trees, so both
# grids reach further. As C -> 0 the ranking tends to that of the class-mean difference direction.
C_GRID = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
GBM_GRID = [(lr, leaves) for lr in (0.03, 0.1) for leaves in (2, 4, 8, 16)]
GBM_STAGES = range(10, 301, 10)  # iterations at which the inner-validation AUROC is checked
COMPLEXITY = {"lr": -1, "gbm": 1}


def staged_scores(model, X: np.ndarray, stages) -> dict:
    """Positive-class probability after each listed number of boosting iterations."""
    wanted, out = set(stages), {}
    for i, p in enumerate(model.staged_predict_proba(X), start=1):
        if i in wanted:
            out[i] = p[:, 1].astype(np.float32)
    return out


def lesion_features(data: CVData, lengths: np.ndarray) -> dict:
    """Per-lesion summaries over the (cut) visit sequence of the original lesions."""
    seq = data.seq
    n = len(seq)
    emb = data.groups["panderm"]
    con = np.clip(data.groups["concepts"].astype(np.float64), 1e-12, 1 - 1e-12)
    con = np.log(con / (1 - con)).astype(np.float32)
    out = {"emb_max": np.empty((n, emb.shape[1]), np.float32), "emb_first": emb[seq[:, 0]].astype(np.float32),
           "emb_mean": np.empty((n, emb.shape[1]), np.float32),
           "con_max": np.empty((n, 7), np.float32), "con_first": con[seq[:, 0]], "con_mean": np.empty((n, 7), np.float32)}
    summ = np.empty((n, 35), np.float32)
    for i in range(n):
        rows = seq[i, :lengths[i]]
        e = emb[rows]
        out["emb_max"][i], out["emb_mean"][i] = e.max(axis=0), e.mean(axis=0)
        c = con[rows]
        out["con_max"][i], out["con_mean"][i] = c.max(axis=0), c.mean(axis=0)
        summ[i] = np.concatenate([c[0], c[-1], c.min(axis=0), c.max(axis=0), c.mean(axis=0)])
    out["con_summary"] = summ
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cut", choices=["none", "first_high_risk", "last_dermoscopy"], default="none")
    ap.add_argument("--experiments", nargs="+", default=list(EXPERIMENTS))
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    data = CVData(Path(args.cache))
    les = data.lesions
    y = les["target"].to_numpy().astype(int)
    lengths = cut_lengths(les, args.cut)
    t0 = time.time()
    feats = lesion_features(data, lengths)
    print(f"features in {time.time() - t0:.0f} s", flush=True)
    folds = json.load(open(args.folds, encoding="utf-8"))["folds"]
    root = Path(args.out) / f"baselines__{args.cut}"
    part = les["participant"].astype(str)
    for fold in folds:
        idx = {s: np.flatnonzero(part.isin(set(fold[s])).to_numpy()) for s in ("train", "val", "test")}
        tag = f"r{fold['repeat']}_f{fold['fold']}"
        for name in args.experiments:
            out_dir = root / name / f"{tag}_s0"
            if (out_dir / "metrics.json").exists():
                continue
            t1 = time.time()
            kind, groups = EXPERIMENTS[name]
            X = np.concatenate([feats[g] for g in groups], axis=1)
            sc = StandardScaler().fit(X[idx["train"]])
            Xtr, Xva, Xte = (sc.transform(X[idx[s]]) for s in ("train", "val", "test"))
            ytr, yva, yte = y[idx["train"]], y[idx["val"]], y[idx["test"]]
            best = (-np.inf, None, None)
            if kind == "lr":
                model = LogisticRegression(class_weight="balanced", max_iter=500, tol=1e-4, warm_start=True)
                for c in C_GRID:  # increasing C, warm-started from the previous solution
                    model.set_params(C=c).fit(Xtr, ytr)
                    s = auroc(yva, model.predict_proba(Xva)[:, 1])
                    if s > best[0]:
                        best = (s, {"C": c}, (model.coef_.copy(), model.intercept_.copy()))
                model.coef_, model.intercept_ = best[2]
                n_params = int(model.coef_.size + 1)
                p_val = model.predict_proba(Xva)[:, 1].astype(np.float32)
                p_test = model.predict_proba(Xte)[:, 1].astype(np.float32)
            else:
                for lr, leaves in GBM_GRID:
                    m = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, max_iter=max(GBM_STAGES),
                                                       min_samples_leaf=50, l2_regularization=1.0,
                                                       class_weight="balanced", early_stopping=False, random_state=0)
                    m.fit(Xtr, ytr)
                    for n_iter, pv in staged_scores(m, Xva, GBM_STAGES).items():  # earliest stage wins ties
                        s = auroc(yva, pv)
                        if s > best[0]:
                            best = (s, {"learning_rate": lr, "max_leaf_nodes": leaves, "n_iter": n_iter}, (m, pv))
                model, p_val = best[2]
                n_iter = best[1]["n_iter"]
                p_test = staged_scores(model, Xte, [n_iter])[n_iter]
                try:  # leaves in the iterations used (private attribute; -1 if sklearn changes it)
                    n_params = int(sum(p.get_n_leaf_nodes() for stage in model._predictors[:n_iter] for p in stage))
                except AttributeError:
                    n_params = -1
            thr = thresholds_from_validation(yva, p_val)
            coefficients = None
            if kind == "lr" and all(g in FEATURE_NAMES for g in groups):  # standardized inputs
                names = [f for g in groups for f in FEATURE_NAMES[g]]
                coefficients = {"intercept": float(model.intercept_[0]),
                                **{f: float(v) for f, v in zip(names, model.coef_[0])}}
            metrics = {"experiment": name, "repeat": fold["repeat"], "fold": fold["fold"], "seed": 0, "kind": kind,
                       "complexity": COMPLEXITY[kind], "inputs": groups, "hyperparameters": best[1],
                       "coefficients": coefficients,
                       "val_auroc": auroc(yva, p_val), "val_auprc": auprc(yva, p_val),
                       "test_auroc": auroc(yte, p_test), "test_auprc": auprc(yte, p_test), "thresholds": thr,
                       "test_at_threshold": {k: evaluate_at(yte, p_test, v) for k, v in thr.items()},
                       "n_params": n_params, "n_train": int(len(ytr)), "n_val": int(len(yva)),
                       "n_test": int(len(yte)), "seconds": round(time.time() - t1, 1)}
            out_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out_dir / "predictions.npz", val_idx=idx["val"], val_p=p_val,
                                test_idx=idx["test"], test_p=p_test)
            with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=1)
            print(f"{tag} {name:24s} val {metrics['val_auroc']:.3f} test {metrics['test_auroc']:.3f} "
                  f"{best[1]} ({metrics['seconds']:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
