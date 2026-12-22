"""Logistic-regression coefficients of the concept models across the CV folds (Table 16).

Reads the metrics.json files that cv/baselines_cv.py writes for lr_mean_concepts and lr_concepts_summary
(cut none) and summarizes each coefficient: mean, SD, range, number of folds in which it is positive, share of
the total absolute weight, and the direction (coefficient vector scaled to unit length). Writes
cv_runs/baselines__none/coefficient_summary.csv.
"""
import glob, json, os, numpy as np, pandas as pd
W = os.environ.get("TBP_WORK", ".")  # working folder with cv_cache/ and cv_runs/ (see README)
out = []
for exp in ("lr_mean_concepts", "lr_concepts_summary"):
    rows = []
    for f in sorted(glob.glob(f"{W}/cv_runs/baselines__none/{exp}/r*_f*_s0/metrics.json")):
        m = json.load(open(f))
        c = m.get("coefficients")
        if c: rows.append({"run": f.split("/")[-2], "C": m["hyperparameters"].get("C"), **c})
    df = pd.DataFrame(rows)
    feats = [k for k in df.columns if k not in ("run", "C", "intercept")]
    print(f"\n{exp}: {len(df)} fits; chosen C values: {pd.Series([str(x) for x in df['C']]).value_counts().to_dict()}")
    s = pd.DataFrame({"mean": df[feats].mean(), "sd": df[feats].std(), "min": df[feats].min(), "max": df[feats].max(),
                      "positive_in": (df[feats] > 0).sum(), "of": len(df)})
    # rank-normalise: share of the total absolute weight per fit
    share = df[feats].abs().div(df[feats].abs().sum(axis=1), axis=0)
    s["abs_share_mean"] = share.mean()
    unit = df[feats].div(np.sqrt((df[feats] ** 2).sum(axis=1)), axis=0)  # direction only, C-free
    s["unit_mean"], s["unit_sd"] = unit.mean(), unit.std()
    s = s.sort_values("abs_share_mean", ascending=False)
    print(s.round(4).to_string())
    s.insert(0, "model", exp); out.append(s.reset_index().rename(columns={"index": "feature"}))
pd.concat(out).to_csv(f"{W}/cv_runs/baselines__none/coefficient_summary.csv", index=False)
