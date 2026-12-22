#!/usr/bin/env python3
"""Summaries of the cross-validated runs of run_cv.py.

For every configuration folder (<imbalance>__<cut>) and experiment:
  - seed ensemble per fold: the mean probability over the seeds that finished;
  - fold summary: mean and SD over the CV folds of the ensemble's test AUROC and AUPRC, and of its
    inner-validation AUROC (the only value used to choose models);
  - out-of-fold (OOF) AUROC: the test-fold predictions of the folds of one repeat pooled, averaged
    over the repeats, with a 95% participant-bootstrap interval (same draws for every model);
  - operating points: thresholds set on each fold's inner validation (Youden, specificity 90%
    and 95%) applied to that fold's test part, counts pooled over the folds of a repeat;
  - verified negatives and strata: positives against histopathology-verified,
    dermoscopy-linked and other negatives; by number of visits, cohort, and whether the positive
    was already high-risk at its first visit; plus no-model baselines (number of visits, cohort);
  - paired comparisons: OOF AUROC differences with paired participant-bootstrap intervals, and the
    corrected repeated-CV t-test (Nadeau and Bengio, 2003) on fold differences, Holm-adjusted;
  - model selection, on inner-validation AUROC only: the highest mean over folds wins, every
    candidate within one standard error of it counts as tied, and the simplest tied one is chosen
    (single visit < pooling < GRU < LSTM / late fusion, then fewer parameters). Also nested: the
    configuration chosen in each fold by that fold's inner validation, scored on that fold's test part.

usage: python analyze_cv.py --cache CACHE --folds folds.json --runs RUNS/kmeans_aug__none [...] --out DIR
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from cv_data import cut_lengths
from cv_metrics import ParticipantBootstrap, auprc, auroc, ci, confusion_at, rates, thresholds_from_validation

Key = Tuple[str, str]  # (configuration, experiment)
CONTROL = re.compile(r"shuffle|reverse|length_one|pre_last|prompts_|pca\d+_|_drop\d|_single\d")  # diagnostics, never selected
DEFAULT_PAIRS = [
    ("longitudinal_embeddings_only", "longitudinal_concepts_only"),
    ("longitudinal_no_metadata", "longitudinal_embeddings_only"),
    ("longitudinal_no_metadata", "longitudinal_concepts_only"),
    ("longitudinal_full", "longitudinal_no_metadata"),
    ("longitudinal_no_metadata", "single_first_emb_concepts"),
    ("longitudinal_no_metadata", "single_last_emb_concepts"),
    ("longitudinal_no_metadata", "max_pool_emb_concepts"),
    ("longitudinal_no_metadata", "mean_pool_emb_concepts"),
    ("longitudinal_no_metadata", "gru_shuffle_order_emb_concepts"),
    ("longitudinal_no_metadata", "gru_reverse_order_emb_concepts"),
    ("longitudinal_no_metadata", "gru_length_one_emb_concepts"),
    ("single_first_embeddings_only", "single_first_concepts"),
    ("single_last_embeddings_only", "single_last_concepts"),
    ("single_first_embeddings_only", "single_last_embeddings_only"),
    ("max_pool_embeddings_only", "max_pool_concepts_only"),
    ("longitudinal_dermlip_only", "longitudinal_concepts_only"),
    ("longitudinal_pca7_panderm", "longitudinal_concepts_only"),
    ("longitudinal_pca7_dermlip", "longitudinal_concepts_only"),
    ("longitudinal_concepts_v2_only", "longitudinal_concepts_only"),
    ("longitudinal_concepts_logit_only", "longitudinal_concepts_only"),
    ("longitudinal_embeddings_only", "longitudinal_concepts_logit_only"),
    ("max_pool_embeddings_only", "max_pool_concepts_logit_only"),
    ("single_first_embeddings_only", "single_first_concepts_logit"),
] + [("longitudinal_concepts_only", f"longitudinal_prompts_{kind}_{i}") for kind in ("random", "nonderm")
     for i in range(5)]
FOCUS = ["longitudinal_no_metadata", "longitudinal_embeddings_only", "longitudinal_concepts_only",
         "longitudinal_full", "single_first_emb_concepts", "single_first_embeddings_only", "max_pool_emb_concepts",
         "max_pool_embeddings_only", "max_pool_concepts_only", "longitudinal_metadata_only",
         "lr_max_emb_concepts", "lr_mean_emb_concepts", "lr_mean_concepts", "lr_concepts_summary"]
# imbalance modes from the fewest design choices to the most (tie rule when comparing modes)
MODE_ORDER = ["all_weighted", "random_aug", "kmeans_aug"]


def holm(pvals: Sequence[float]) -> List[float]:
    p = np.asarray(pvals, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    running = 0.0
    for rank, i in enumerate(ok[np.argsort(p[ok])]):
        running = max(running, min(1.0, (len(ok) - rank) * p[i]))
        out[i] = running
    return out.tolist()


def fmt(x, nd=3):
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


class Runs:
    """Finished runs of one or more configuration folders, with seed ensembles per fold."""

    def __init__(self, run_dirs: Sequence[Path]):
        self.rows: List[Dict] = []
        self.ens: Dict[Key, Dict[Tuple[int, int], Dict]] = {}
        for d in map(Path, run_dirs):
            config = d.name
            groups = defaultdict(list)
            for mfile in sorted(d.glob("*/r*_f*_s*/metrics.json")):
                m = json.load(open(mfile, encoding="utf-8"))
                m["config"], m["dir"] = config, str(mfile.parent)
                self.rows.append(m)
                groups[(m["experiment"], m["repeat"], m["fold"])].append(m)
            for (exp, r, k), ms in groups.items():
                zs = [dict(np.load(Path(m["dir"]) / "predictions.npz")) for m in ms]
                vi, ti = zs[0]["val_idx"], zs[0]["test_idx"]
                if any(not (np.array_equal(z["val_idx"], vi) and np.array_equal(z["test_idx"], ti)) for z in zs[1:]):
                    raise RuntimeError(f"seeds of {config}/{exp} r{r} f{k} were evaluated on different lesions")
                self.ens.setdefault((config, exp), {})[(r, k)] = {
                    "val_idx": vi, "val_p": np.mean([z["val_p"] for z in zs], axis=0),
                    "test_idx": ti, "test_p": np.mean([z["test_p"] for z in zs], axis=0),
                    "seeds": sorted(m["seed"] for m in ms), "complexity": ms[0]["complexity"],
                    "n_params": ms[0]["n_params"],
                    "single_seed_test_auroc": float(np.mean([m["test_auroc"] for m in ms])),
                }

    def configs(self) -> List[str]:
        return sorted({c for c, _ in self.ens})

    def keys(self, config: Optional[str] = None) -> List[Key]:
        return sorted(k for k in self.ens if config is None or k[0] == config)


class Analyzer:
    def __init__(self, runs: Runs, lesions: pd.DataFrame, folds_meta: Dict, n_boot: int, seed: int):
        self.runs, self.les = runs, lesions
        self.y = lesions["target"].to_numpy().astype(int)
        self.n_splits = int(folds_meta["n_splits"])
        f = folds_meta["folds"]
        self.test_train_ratio = float(np.mean([x["n_test_lesions"] / (x["n_train_lesions"] + x["n_val_lesions"])
                                               for x in f]))
        self.boot = ParticipantBootstrap(lesions["participant"].to_numpy(), n_boot, seed)
        self._oof: Dict[Key, Dict[int, Tuple[np.ndarray, bool]]] = {}
        self._rep: Dict[Tuple, np.ndarray] = {}
        self._masks: Dict[str, Dict[str, np.ndarray]] = {}

    # ---------------------------------------------------------------- per fold
    def fold_table(self) -> pd.DataFrame:
        rows = []
        for key in self.runs.keys():
            for (r, k), e in sorted(self.runs.ens[key].items()):
                yv, yt = self.y[e["val_idx"]], self.y[e["test_idx"]]
                rows.append({"config": key[0], "experiment": key[1], "repeat": r, "fold": k,
                             "n_seeds": len(e["seeds"]), "val_auroc": auroc(yv, e["val_p"]),
                             "test_auroc": auroc(yt, e["test_p"]), "test_auprc": auprc(yt, e["test_p"]),
                             "single_seed_test_auroc": e["single_seed_test_auroc"],
                             "complexity": e["complexity"], "n_params": e["n_params"]})
        return pd.DataFrame(rows)

    # ---------------------------------------------------------------- out of fold
    def oof(self, key: Key) -> Dict[int, Tuple[np.ndarray, bool]]:
        if key not in self._oof:
            folds = self.runs.ens[key]
            res = {}
            for r in sorted({r for r, _ in folds}):
                ks = [k for rr, k in folds if rr == r]
                p = np.full(len(self.y), np.nan)
                for k in ks:
                    p[folds[(r, k)]["test_idx"]] = folds[(r, k)]["test_p"]
                res[r] = (p, len(ks) == self.n_splits)
            self._oof[key] = res
        return self._oof[key]

    def repeats_used(self, key: Key) -> Tuple[List[int], bool]:
        o = self.oof(key)
        complete = [r for r, (_, c) in o.items() if c]
        return (complete, False) if complete else (sorted(o), True)

    def masks(self, config: str) -> Dict[str, np.ndarray]:
        if config not in self._masks:
            les, y = self.les, self.y
            cut = config.split("__", 1)[1] if "__" in config else "none"
            lengths = cut_lengths(les, cut)
            pos, neg = y == 1, y == 0
            ver = les["verified_histopathology"].to_numpy(bool)
            der = les["dermoscopy_linked"].to_numpy(bool)
            first = les["pos_first_high_risk"].to_numpy()
            high = les["cohort"].astype(str).str.lower().str.startswith("high").to_numpy()
            m = {"all lesions": np.ones(len(y), bool),
                 "negatives: histopathology-verified": pos | (neg & ver),
                 "negatives: dermoscopy-linked": pos | (neg & der),
                 "negatives: not dermoscopy-linked": pos | (neg & ~der),
                 "positives: high-risk at first visit": neg | (pos & (first == 0)),
                 "positives: high-risk only later": neg | (pos & (first > 0)),
                 "cohort: high-risk": high, "cohort: general": ~high}
            for L in sorted(set(np.minimum(lengths, 5))):
                m[f"visits: {L}" + ("+" if L == 5 else "")] = np.minimum(lengths, 5) == L
            if (lengths >= 3).any() and (lengths < 3).any():
                m["visits: 3 or more"] = lengths >= 3
            self._masks[config] = m
            self._masks[config + "#lengths"] = {"lengths": lengths, "high": high}
        return self._masks[config]

    def _boot(self, key: Key, r: int, mask_name: str, m: np.ndarray, metric: str = "auroc") -> np.ndarray:
        ck = (key, r, mask_name, metric)
        if ck not in self._rep:
            fn = self.boot.auroc if metric == "auroc" else self.boot.auprc
            self._rep[ck] = fn(self.y, self.oof(key)[r][0], m)
        return self._rep[ck]

    def pooled(self, key: Key, mask_name: str = "all lesions", with_ci: bool = False) -> Dict[str, object]:
        mask = self.masks(key[0])[mask_name]
        reps, partial = self.repeats_used(key)
        vals, aps, boots, boots_ap = [], [], [], []
        for r in reps:
            p = self.oof(key)[r][0]
            m = np.isfinite(p) & mask
            vals.append(auroc(self.y[m], p[m]))
            aps.append(auprc(self.y[m], p[m]))
            if with_ci:
                boots.append(self._boot(key, r, mask_name, m))
                boots_ap.append(self._boot(key, r, mask_name, m, "auprc"))
        m0 = np.isfinite(self.oof(key)[reps[0]][0]) & mask
        out = {"oof_auroc": float(np.mean(vals)), "oof_auroc_repeat_min": float(np.min(vals)),
               "oof_auroc_repeat_max": float(np.max(vals)), "oof_auprc": float(np.mean(aps)),
               "n_repeats": len(reps), "partial": partial,
               "n_pos": int(self.y[m0].sum()), "n_neg": int((self.y[m0] == 0).sum())}
        if with_ci:
            lo, hi = ci(np.mean(boots, axis=0))
            lo_ap, hi_ap = ci(np.mean(boots_ap, axis=0))
            out.update({"ci_low": lo, "ci_high": hi, "auprc_ci_low": lo_ap, "auprc_ci_high": hi_ap})
        return out

    # ---------------------------------------------------------------- comparisons
    def paired(self, a: Key, b: Key) -> Dict[str, object]:
        fa, fb = self.runs.ens[a], self.runs.ens[b]
        common = sorted(set(fa) & set(fb))
        d = np.asarray([auroc(self.y[fa[f]["test_idx"]], fa[f]["test_p"]) -
                        auroc(self.y[fb[f]["test_idx"]], fb[f]["test_p"]) for f in common])
        out = {"a": "/".join(a), "b": "/".join(b), "n_folds": len(common),
               "fold_diff_mean": float(d.mean()) if len(d) else np.nan,
               "fold_diff_sd": float(d.std(ddof=1)) if len(d) > 1 else np.nan,
               "folds_a_better": int((d > 0).sum())}
        if len(d) > 1 and d.std(ddof=1) > 0:
            t = d.mean() / np.sqrt((1.0 / len(d) + self.test_train_ratio) * d.var(ddof=1))
            out["corrected_t"], out["corrected_t_p"] = float(t), float(2 * stats.t.sf(abs(t), len(d) - 1))
        else:
            out["corrected_t"], out["corrected_t_p"] = np.nan, np.nan
        d_ap = np.asarray([auprc(self.y[fa[f]["test_idx"]], fa[f]["test_p"]) -
                           auprc(self.y[fb[f]["test_idx"]], fb[f]["test_p"]) for f in common])
        out.update({"fold_auprc_diff_mean": float(d_ap.mean()) if len(d_ap) else np.nan,
                    "folds_a_better_auprc": int((d_ap > 0).sum())})
        ra, _ = self.repeats_used(a)
        rb, _ = self.repeats_used(b)
        reps = [r for r in ra if r in rb]
        if reps:
            for metric, fn, boot_fn, prefix in (("auroc", auroc, self.boot.auroc, ""),
                                                ("auprc", auprc, self.boot.auprc, "auprc_")):
                diffs, boots = [], []
                for r in reps:
                    pa, pb = self.oof(a)[r][0], self.oof(b)[r][0]
                    m = np.isfinite(pa) & np.isfinite(pb)
                    diffs.append(fn(self.y[m], pa[m]) - fn(self.y[m], pb[m]))
                    if m.all():  # complete repeats: reuse the cached replicates of the whole cohort
                        boots.append(self._boot(a, r, "all lesions", m, metric) -
                                     self._boot(b, r, "all lesions", m, metric))
                    else:
                        boots.append(boot_fn(self.y, pa, m) - boot_fn(self.y, pb, m))
                bv = np.mean(boots, axis=0)
                bv = bv[np.isfinite(bv)]
                lo, hi = ci(bv)
                out.update({f"oof_{prefix}diff": float(np.mean(diffs)), f"oof_{prefix}diff_ci_low": lo,
                            f"oof_{prefix}diff_ci_high": hi,
                            f"bootstrap_{prefix}p": float(min(1.0, 2 * min((bv <= 0).mean(), (bv >= 0).mean())))})
            out["oof_repeats"] = len(reps)
        return out

    # ---------------------------------------------------------------- selection
    def selection(self, keys: Sequence[Key], ft: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for key in keys:
            sub = ft[(ft.config == key[0]) & (ft.experiment == key[1])]
            if sub.empty:
                continue
            n = len(sub)
            rows.append({"config": key[0], "experiment": key[1], "n_folds": n,
                         "val_auroc_mean": sub.val_auroc.mean(),
                         "val_auroc_se": sub.val_auroc.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0,
                         "complexity": int(sub.complexity.iloc[0]), "n_params": int(sub.n_params.iloc[0]),
                         "test_auroc_mean": sub.test_auroc.mean()})
        t = pd.DataFrame(rows)
        if t.empty:
            return t
        n_max = t.n_folds.max()
        t["eligible"] = t.n_folds == n_max  # only configurations run on every fold compete
        best = t[t.eligible].sort_values("val_auroc_mean", ascending=False).iloc[0]
        t["tied_with_best"] = t.eligible & (t.val_auroc_mean >= best.val_auroc_mean - best.val_auroc_se)
        chosen = t[t.tied_with_best].sort_values(["complexity", "n_params", "experiment"]).iloc[0]
        t["best_val"] = (t.config == best.config) & (t.experiment == best.experiment)
        t["chosen"] = (t.config == chosen.config) & (t.experiment == chosen.experiment)
        return t.sort_values("val_auroc_mean", ascending=False)

    @staticmethod
    def compare_configs(configs: Sequence[str], ft: pd.DataFrame) -> pd.DataFrame:
        """Configurations (e.g. imbalance modes) on the experiments and folds they all share: per fold, the
        mean over those experiments; then mean and SE over folds. Highest validation mean wins; within
        one SE the configuration with the fewest design choices (MODE_ORDER) is chosen."""
        sub = ft[ft.config.isin(configs) & ~ft.experiment.str.contains(CONTROL)]
        common = set.intersection(*[set(sub[sub.config == c].experiment) for c in configs])
        sub = sub[sub.experiment.isin(common)]
        full = sub.groupby(["config", "repeat", "fold"]).experiment.nunique().reset_index()
        full = full[full.experiment == len(common)]
        if not common or full.config.nunique() < len(configs):
            return pd.DataFrame()
        folds = set.intersection(*[set(zip(g.repeat, g.fold)) for _, g in full.groupby("config")])
        sub = sub[[f in folds for f in zip(sub.repeat, sub.fold)]]
        per_fold = sub.groupby(["config", "repeat", "fold"]).agg(val=("val_auroc", "mean"), test=("test_auroc", "mean"))
        t = per_fold.groupby("config").agg(n_folds=("val", "size"), val_mean=("val", "mean"), val_sd=("val", "std"),
                                           test_mean=("test", "mean"), test_sd=("test", "std")).reset_index()
        t["val_se"] = (t.val_sd / np.sqrt(t.n_folds)).fillna(0.0)
        t["experiments"] = ", ".join(sorted(common))
        if t.empty:
            return t
        best = t.sort_values("val_mean", ascending=False).iloc[0]
        t["tied_with_best"] = t.val_mean >= best.val_mean - best.val_se
        rank = {m: i for i, m in enumerate(MODE_ORDER)}
        t["order"] = [rank.get(c.split("__", 1)[0], len(rank)) for c in t.config]
        chosen = t[t.tied_with_best].sort_values(["order", "config"]).iloc[0].config
        t["chosen"] = t.config == chosen
        return t.drop(columns="order").sort_values("val_mean", ascending=False)

    def nested(self, keys: Sequence[Key], ft: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        sub = ft[ft.apply(lambda r: (r.config, r.experiment) in set(keys), axis=1)]
        rows = []
        oofs: Dict[int, np.ndarray] = defaultdict(lambda: np.full(len(self.y), np.nan))
        for (r, k), g in sub.groupby(["repeat", "fold"]):
            g = g.sort_values(["val_auroc", "complexity", "n_params"], ascending=[False, True, True])
            c = g.iloc[0]
            e = self.runs.ens[(c.config, c.experiment)][(r, k)]
            oofs[r][e["test_idx"]] = e["test_p"]
            rows.append({"repeat": r, "fold": k, "chosen": f"{c.config}/{c.experiment}",
                         "val_auroc": c.val_auroc, "test_auroc": c.test_auroc})
        t = pd.DataFrame(rows)
        summary = {"folds": len(t), "test_auroc_mean": float(t.test_auroc.mean()) if len(t) else np.nan,
                   "test_auroc_sd": float(t.test_auroc.std(ddof=1)) if len(t) > 1 else np.nan,
                   "times_chosen": t.chosen.value_counts().to_dict() if len(t) else {}}
        full = [r for r in oofs if (t.repeat == r).sum() == self.n_splits]
        if full:
            vals = [auroc(self.y, oofs[r]) for r in full]
            summary.update({"oof_auroc": float(np.mean(vals)), "oof_repeats": len(full)})
        return t, summary

    # ---------------------------------------------------------------- operating points
    def operating_points(self, key: Key) -> List[Dict]:
        counts = defaultdict(lambda: defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0}))
        nfold = defaultdict(int)
        for (r, k), e in self.runs.ens[key].items():
            nfold[r] += 1
            for name, thr in thresholds_from_validation(self.y[e["val_idx"]], e["val_p"]).items():
                c = confusion_at(self.y[e["test_idx"]], e["test_p"], thr)
                for kk, v in c.items():
                    counts[name][r][kk] += v
        rows = []
        for name, reps in counts.items():
            use = [r for r in reps if nfold[r] == self.n_splits] or list(reps)
            rr = [rates(reps[r]) for r in use]
            row = {"config": key[0], "experiment": key[1], "operating_point": name, "n_repeats": len(use),
                   "partial": nfold[use[0]] != self.n_splits}
            for metric in rr[0]:
                row[metric] = float(np.mean([x[metric] for x in rr]))
            row["tp_per_repeat"] = float(np.mean([reps[r]["tp"] for r in use]))
            row["fp_per_repeat"] = float(np.mean([reps[r]["fp"] for r in use]))
            rows.append(row)
        return rows

    def baselines(self, config: str) -> List[Dict]:
        self.masks(config)
        aux = self._masks[config + "#lengths"]
        rows = []
        for name, score in (("number of visits", aux["lengths"].astype(float)),
                            ("high-risk cohort", aux["high"].astype(float))):
            rows.append({"config": config, "baseline": name, "auroc": auroc(self.y, score),
                         **dict(zip(("ci_low", "ci_high"), ci(self.boot.auroc(self.y, score))))})
        return rows


def resolve(spec: str, configs: Sequence[str], available: set) -> List[Key]:
    if "/" in spec:
        c, e = spec.split("/", 1)
        return [(c, e)] if (c, e) in available else []
    return [(c, spec) for c in configs if (c, spec) in available]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="configuration folders <imbalance>__<cut>")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", nargs="*", default=None, help="A:B, each [config/]experiment (replaces the defaults)")
    ap.add_argument("--extra-pairs", nargs="*", default=[], help="A:B added to the default pairs")
    ap.add_argument("--exclude", default=None, help="regex: experiments left out of this analysis")
    ap.add_argument("--focus", nargs="*", default=None, help="experiments that get bootstrap intervals everywhere")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lesions = pd.read_pickle(Path(args.cache) / "lesions.pkl")
    folds_meta = json.load(open(args.folds, encoding="utf-8"))
    runs = Runs([Path(r) for r in args.runs])
    if args.exclude:
        drop = re.compile(args.exclude)
        runs.ens = {k: v for k, v in runs.ens.items() if not drop.search(k[1])}
        runs.rows = [m for m in runs.rows if not drop.search(m["experiment"])]
    if not runs.ens:
        raise SystemExit("No finished runs found")
    an = Analyzer(runs, lesions, folds_meta, args.n_boot, args.seed)
    configs, available = runs.configs(), set(runs.ens)

    ft = an.fold_table()
    ft.to_csv(out / "folds_ensemble.csv", index=False)
    pd.DataFrame([{k: v for k, v in m.items() if not isinstance(v, (dict, list))} for m in runs.rows]) \
        .to_csv(out / "runs.csv", index=False)

    # selection (per configuration, and across configurations with the same cut)
    sel_tables, chosen = [], []
    for config in configs:
        cand = [k for k in runs.keys(config) if not CONTROL.search(k[1])]
        t = an.selection(cand, ft)
        if not t.empty:
            t["scope"] = config
            sel_tables.append(t)
            chosen += [(r.config, r.experiment) for r in t[t.chosen].itertuples()]
    cuts = defaultdict(list)
    for c in configs:
        cuts[c.split("__", 1)[1] if "__" in c else "none"].append(c)
    config_tables = []
    for cut, cs in cuts.items():
        if len(cs) > 1:
            t = an.selection([k for c in cs for k in runs.keys(c) if not CONTROL.search(k[1])], ft)
            t["scope"] = f"across imbalance modes (cut={cut})"
            sel_tables.append(t)
            ct = an.compare_configs(cs, ft)
            if not ct.empty:
                ct["cut"] = cut
                config_tables.append(ct)
    config_cmp = pd.concat(config_tables, ignore_index=True) if config_tables else pd.DataFrame()
    config_cmp.to_csv(out / "config_comparison.csv", index=False)
    selection = pd.concat(sel_tables, ignore_index=True) if sel_tables else pd.DataFrame()
    selection.to_csv(out / "selection.csv", index=False)
    nested_rows, nested_summary = [], {}
    for config in configs:
        cand = [k for k in runs.keys(config) if not CONTROL.search(k[1])]
        t, s = an.nested(cand, ft)
        t["config"] = config
        nested_rows.append(t)
        nested_summary[config] = s
    pd.concat(nested_rows, ignore_index=True).to_csv(out / "nested_selection.csv", index=False)

    # experiment summary: folds + OOF (bootstrap intervals for focus and chosen experiments)
    focus = set(args.focus if args.focus is not None else FOCUS)
    summary = []
    for key in runs.keys():
        sub = ft[(ft.config == key[0]) & (ft.experiment == key[1])]
        want_ci = key[1] in focus or key in chosen
        po = an.pooled(key, with_ci=want_ci)
        summary.append({"config": key[0], "experiment": key[1], "n_folds": len(sub),
                        "seeds_per_fold": float(sub.n_seeds.mean()),
                        "val_auroc_mean": sub.val_auroc.mean(), "val_auroc_sd": sub.val_auroc.std(ddof=1),
                        "test_auroc_mean": sub.test_auroc.mean(), "test_auroc_sd": sub.test_auroc.std(ddof=1),
                        "test_auprc_mean": sub.test_auprc.mean(),
                        "single_seed_test_auroc_mean": sub.single_seed_test_auroc.mean(), **po})
    summary = pd.DataFrame(summary)
    summary.to_csv(out / "summary.csv", index=False)

    # paired comparisons
    pair_specs = [tuple(p.split(":", 1)) for p in args.pairs] if args.pairs else list(DEFAULT_PAIRS)
    pair_specs += [tuple(p.split(":", 1)) for p in args.extra_pairs]
    prs = []
    for a_spec, b_spec in pair_specs:
        if "/" in a_spec or "/" in b_spec:
            ka, kb = resolve(a_spec, configs, available), resolve(b_spec, configs, available)
            if ka and kb:
                prs.append(an.paired(ka[0], kb[0]))
        else:
            for c in configs:
                if (c, a_spec) in available and (c, b_spec) in available:
                    prs.append(an.paired((c, a_spec), (c, b_spec)))
    pairs = pd.DataFrame(prs)
    if not pairs.empty:
        pairs["corrected_t_p_holm"] = holm(pairs.corrected_t_p.tolist())
        if "bootstrap_p" in pairs:
            pairs["bootstrap_p_holm"] = holm(pairs.bootstrap_p.tolist())
        if "bootstrap_auprc_p" in pairs:
            pairs["bootstrap_auprc_p_holm"] = holm(pairs.bootstrap_auprc_p.tolist())
    pairs.to_csv(out / "paired.csv", index=False)

    # operating points, strata, verified negatives, baselines
    op = pd.DataFrame([row for key in runs.keys() for row in an.operating_points(key)])
    op.to_csv(out / "operating_points.csv", index=False)
    strata = []
    for key in runs.keys():
        want_ci = key[1] in focus or key in chosen
        for name in an.masks(key[0]):
            if name == "all lesions":
                continue
            try:
                strata.append({"config": key[0], "experiment": key[1], "subset": name,
                               **an.pooled(key, name, with_ci=want_ci)})
            except ValueError:
                pass
    strata = pd.DataFrame(strata)
    strata.to_csv(out / "strata.csv", index=False)
    base = pd.DataFrame([row for c in configs for row in an.baselines(c)])
    base.to_csv(out / "baselines.csv", index=False)

    # composition of every fold part: positives and the three kinds of negatives
    part_ids = lesions["participant"].astype(str)
    ver = lesions["verified_histopathology"].to_numpy(bool)
    der = lesions["dermoscopy_linked"].to_numpy(bool)
    comp = []
    for fo in folds_meta["folds"]:
        for name in ("train", "val", "test"):
            m = part_ids.isin(set(fo[name])).to_numpy()
            yy = an.y[m]
            comp.append({"repeat": fo["repeat"], "fold": fo["fold"], "part": name, "lesions": int(m.sum()),
                         "positives": int(yy.sum()), "negatives_histopathology": int(((yy == 0) & ver[m]).sum()),
                         "negatives_dermoscopy_linked": int(((yy == 0) & der[m]).sum()),
                         "negatives_default_benign": int(((yy == 0) & ~ver[m] & ~der[m]).sum())})
    comp = pd.DataFrame(comp)
    comp.to_csv(out / "split_composition.csv", index=False)

    # report
    lines = ["# Cross-validation results", "",
             f"Configurations: {', '.join(configs)}. Folds: {folds_meta['n_splits']} x {folds_meta['n_repeats']} "
             f"(participant level). Bootstrap: {args.n_boot} participant resamples.", ""]
    for config in configs:
        s = summary[summary.config == config].sort_values("val_auroc_mean", ascending=False)
        tab = pd.DataFrame({
            "experiment": s.experiment, "folds": s.n_folds, "seeds": s.seeds_per_fold.map(lambda v: f"{v:.1f}"),
            "val AUROC": [f"{fmt(m)} ± {fmt(sd)}" for m, sd in zip(s.val_auroc_mean, s.val_auroc_sd)],
            "test AUROC (folds)": [f"{fmt(m)} ± {fmt(sd)}" for m, sd in zip(s.test_auroc_mean, s.test_auroc_sd)],
            "OOF AUROC": [fmt(v) + (f" [{fmt(lo)}, {fmt(hi)}]" if np.isfinite(lo) else "") + (" (partial)" if p else "")
                          for v, lo, hi, p in zip(s.oof_auroc, s.get("ci_low", pd.Series(np.nan, index=s.index)),
                                                  s.get("ci_high", pd.Series(np.nan, index=s.index)), s.partial)],
            "test AUPRC": s.test_auprc_mean.map(fmt),
            "OOF AUPRC": [fmt(v) + (f" [{fmt(lo)}, {fmt(hi)}]" if np.isfinite(lo) else "")
                          for v, lo, hi in zip(s.oof_auprc, s.get("auprc_ci_low", pd.Series(np.nan, index=s.index)),
                                               s.get("auprc_ci_high", pd.Series(np.nan, index=s.index)))]})
        lines += [f"## {config}", "", "Sorted by inner-validation AUROC (mean ± SD over folds).", "", md_table(tab), ""]
        if not selection.empty:
            ch = selection[(selection.scope == config) & selection.chosen]
            bv = selection[(selection.scope == config) & selection.best_val]
            if len(ch):
                lines.append(f"Selection rule: best inner-validation AUROC is {bv.experiment.iloc[0]} "
                             f"({fmt(bv.val_auroc_mean.iloc[0])} ± SE {fmt(bv.val_auroc_se.iloc[0])}); chosen "
                             f"(simplest within one SE): **{ch.experiment.iloc[0]}**.")
        ns = nested_summary.get(config, {})
        if ns:
            lines.append(f"Nested selection: test AUROC {fmt(ns.get('test_auroc_mean'))} ± "
                         f"{fmt(ns.get('test_auroc_sd'))} over {ns.get('folds')} folds"
                         + (f", OOF {fmt(ns['oof_auroc'])}" if "oof_auroc" in ns else "")
                         + f"; chosen: {ns.get('times_chosen')}.")
        lines.append("")
    if not config_cmp.empty:
        ct = config_cmp[["cut", "config", "n_folds", "val_mean", "val_se", "test_mean", "test_sd", "tied_with_best",
                         "chosen"]].copy()
        for c in ("val_mean", "val_se", "test_mean", "test_sd"):
            ct[c] = ct[c].map(fmt)
        lines += ["## Imbalance modes compared on their shared experiments", "",
                  f"Experiments: {config_cmp.experiments.iloc[0]}. Per fold, the mean over these experiments; the "
                  "highest inner-validation mean wins, and within one SE the mode with the fewest design choices "
                  f"is chosen ({' < '.join(MODE_ORDER)}).", "", md_table(ct), ""]
    if not pairs.empty:
        cols = ["a", "b", "n_folds", "fold_diff_mean", "folds_a_better", "corrected_t_p", "corrected_t_p_holm"]
        if "oof_diff" in pairs:
            cols += ["oof_diff", "oof_diff_ci_low", "oof_diff_ci_high", "bootstrap_p"]
        pt = pairs[cols].copy()
        for c in pt.columns:
            if pt[c].dtype.kind == "f":
                pt[c] = pt[c].map(fmt)
        lines += ["## Paired comparisons (A minus B)", "", md_table(pt), ""]
        if "oof_auprc_diff" in pairs:
            pa = pairs[["a", "b", "fold_auprc_diff_mean", "folds_a_better_auprc", "oof_auprc_diff",
                        "oof_auprc_diff_ci_low", "oof_auprc_diff_ci_high", "bootstrap_auprc_p",
                        "bootstrap_auprc_p_holm"]].copy()
            for c in pa.columns:
                if pa[c].dtype.kind == "f":
                    pa[c] = pa[c].map(fmt)
            lines += ["## Paired AUPRC comparisons (A minus B)", "", md_table(pa), ""]
    if not op.empty:
        keep = [(r.config, r.experiment) for r in summary.itertuples() if r.experiment in focus or
                (r.config, r.experiment) in chosen]
        ot = op[[(c, e) in set(keep) for c, e in zip(op.config, op.experiment)]]
        if not ot.empty:
            ot = ot[["config", "experiment", "operating_point", "sensitivity", "specificity", "balanced_accuracy",
                     "ppv", "flagged_share", "reviewed_per_detection", "tp_per_repeat", "fp_per_repeat"]].copy()
            for c in ot.columns[3:]:
                ot[c] = ot[c].map(lambda v: fmt(v, 1) if abs(v) >= 10 else fmt(v))
            lines += ["## Operating points (thresholds from each fold's inner validation; test parts pooled per "
                      "repeat, mean over repeats)", "", md_table(ot), ""]
    if not base.empty:
        bt = base.copy()
        for c in ("auroc", "ci_low", "ci_high"):
            bt[c] = bt[c].map(fmt)
        lines += ["## No-model baselines", "", md_table(bt), ""]
    tc = comp[comp.part == "test"]
    lines += ["## Fold composition (test parts)", "",
              f"Per test part: {tc.positives.min()}-{tc.positives.max()} positives, "
              f"{tc.negatives_histopathology.min()}-{tc.negatives_histopathology.max()} histopathology-verified "
              f"negatives, {tc.negatives_dermoscopy_linked.min()}-{tc.negatives_dermoscopy_linked.max()} "
              f"dermoscopy-linked negatives, {tc.negatives_default_benign.min()}-{tc.negatives_default_benign.max()} "
              "default-benign negatives (split_composition.csv has every part).", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    with open(out / "selection_summary.json", "w", encoding="utf-8") as f:
        json.dump({"chosen_per_config": ["/".join(k) for k in chosen], "nested": nested_summary,
                   "test_train_ratio": an.test_train_ratio}, f, indent=1, default=str)
    print((out / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
