"""Metrics shared by run_cv.py and analyze_cv.py (no torch needed)."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def auroc(y, p) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def auprc(y, p) -> float:
    return float(average_precision_score(y, p)) if np.sum(y) > 0 else float("nan")


def thresholds_from_validation(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    """Youden, and the lowest thresholds keeping validation specificity >= 90% / 95% (rule: p >= thr)."""
    p = np.asarray(p, dtype=np.float32)
    if len(np.unique(y)) < 2:
        return {"youden": 0.5, "spec90": 0.5, "spec95": 0.5}
    fpr, tpr, thr = roc_curve(y, p)
    i = int(np.nanargmax(tpr - fpr))
    out = {"youden": float(thr[i]) if np.isfinite(thr[i]) else 0.5}
    neg = np.sort(p[np.asarray(y) == 0])
    for name, spec in (("spec90", 0.90), ("spec95", 0.95)):
        k = max(1, int(np.ceil(spec * len(neg))))  # at least k negatives must fall below the threshold
        out[name] = float(np.nextafter(neg[k - 1], np.float32(np.inf)))
    return out


def confusion_at(y: np.ndarray, p: np.ndarray, thr: float) -> Dict[str, int]:
    pred = np.asarray(p, dtype=np.float32) >= np.float32(thr)
    y = np.asarray(y)
    return {"tp": int((pred & (y == 1)).sum()), "fp": int((pred & (y == 0)).sum()),
            "fn": int((~pred & (y == 1)).sum()), "tn": int((~pred & (y == 0)).sum())}


def rates(c: Dict[str, int]) -> Dict[str, float]:
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    n = tp + fp + fn + tn
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    return {"sensitivity": sens, "specificity": spec, "balanced_accuracy": (sens + spec) / 2,
            "ppv": tp / (tp + fp) if tp + fp else float("nan"),
            "flagged_share": (tp + fp) / n if n else float("nan"),
            "reviewed_per_detection": (tp + fp) / tp if tp else float("nan")}


def evaluate_at(y: np.ndarray, p: np.ndarray, thr: float) -> Dict[str, float]:
    c = confusion_at(y, p, thr)
    return {**c, **rates(c)}


class ParticipantBootstrap:
    """Participant-level bootstrap as integer weights: replicate b gives each lesion the number of
    times its participant was drawn. The same draws are reused for every score vector, so
    differences between models (and averages over CV repeats) are paired."""

    def __init__(self, participants: np.ndarray, n_boot: int = 1000, seed: int = 2026):
        self.codes, uniq = pd.factorize(pd.Series(participants).astype(str))
        n = len(uniq)
        rng = np.random.RandomState(seed)
        self.counts = np.stack([np.bincount(rng.randint(0, n, n), minlength=n) for _ in range(n_boot)])

    def auroc(self, y: np.ndarray, p: np.ndarray, mask: np.ndarray = None, chunk: int = 100) -> np.ndarray:
        """AUROC in every replicate (NaN where a replicate lacks one class); replicates in chunks."""
        y = np.asarray(y)
        p = np.asarray(p, dtype=np.float64)
        codes = self.codes
        if mask is not None:
            y, p, codes = y[mask], p[mask], codes[mask]
        order = np.argsort(p, kind="mergesort")
        ps, ys, cs = p[order], y[order].astype(np.float64), codes[order]
        starts = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]])  # groups of tied scores
        out = np.empty(len(self.counts))
        for s in range(0, len(self.counts), chunk):
            w = self.counts[s:s + chunk][:, cs].astype(np.float64)  # [replicates, lesions]
            wp = np.add.reduceat(w * ys, starts, axis=1)
            wn = np.add.reduceat(w * (1.0 - ys), starts, axis=1)
            num = (wp * (np.cumsum(wn, axis=1) - 0.5 * wn)).sum(axis=1)
            den = wp.sum(axis=1) * wn.sum(axis=1)
            out[s:s + chunk] = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
        return out

    def auprc(self, y: np.ndarray, p: np.ndarray, mask: np.ndarray = None, chunk: int = 100) -> np.ndarray:
        """Average precision (as sklearn's, tied scores grouped) in every replicate (NaN without positives)."""
        y = np.asarray(y)
        p = np.asarray(p, dtype=np.float64)
        codes = self.codes
        if mask is not None:
            y, p, codes = y[mask], p[mask], codes[mask]
        order = np.argsort(-p, kind="mergesort")  # descending scores
        ps, ys, cs = p[order], y[order].astype(np.float64), codes[order]
        starts = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]])
        out = np.empty(len(self.counts))
        for s in range(0, len(self.counts), chunk):
            w = self.counts[s:s + chunk][:, cs].astype(np.float64)
            tp = np.cumsum(np.add.reduceat(w * ys, starts, axis=1), axis=1)
            fp = np.cumsum(np.add.reduceat(w * (1.0 - ys), starts, axis=1), axis=1)
            total = tp[:, -1:]
            precision = tp / np.where(tp + fp > 0, tp + fp, 1.0)
            recall = tp / np.where(total > 0, total, 1.0)
            ap = (np.diff(recall, axis=1, prepend=0.0) * precision).sum(axis=1)
            out[s:s + chunk] = np.where(total[:, 0] > 0, ap, np.nan)
        return out


def ci(values: np.ndarray, alpha: float = 0.05):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return float("nan"), float("nan")
    return float(np.percentile(v, 100 * alpha / 2)), float(np.percentile(v, 100 * (1 - alpha / 2)))
