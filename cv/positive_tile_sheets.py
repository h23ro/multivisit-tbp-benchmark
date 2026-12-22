#!/usr/bin/env python3
"""Contact sheets of the tile sequences of the positive lesions.

They show what the later tiles of the positives look like (a scar, a dressing or a biopsy site after an
excision would let a model learn post-procedural appearance) and how per-visit diagnoses are assigned. Each
row is one lesion; each tile is captioned with the timepoint, the per-visit diagnosis and "D" when the visit
has a linked dermoscopy image. Positives come first (those high-risk at their first visit, then those
high-risk only later), followed by a sample of negatives for comparison.

Output: <out>/positives_<k>.png, <out>/negatives_<k>.png and <out>/sheet_index.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

TILE, CAP, PAD, LEFT = 150, 30, 6, 190


def font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def tile_image(path: str) -> Image.Image:
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((TILE, TILE), Image.BICUBIC)
            canvas = Image.new("RGB", (TILE, TILE), (255, 255, 255))
            canvas.paste(im, ((TILE - im.width) // 2, (TILE - im.height) // 2))
            return canvas
    except Exception:
        canvas = Image.new("RGB", (TILE, TILE), (200, 200, 200))
        ImageDraw.Draw(canvas).text((10, TILE // 2), "missing", fill=(0, 0, 0), font=font(14))
        return canvas


def sheet(rows: list, title: str, max_visits: int) -> Image.Image:
    w = LEFT + max_visits * (TILE + PAD) + PAD
    h = 40 + len(rows) * (TILE + CAP + PAD)
    img = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((PAD, 8), title, fill=(0, 0, 0), font=font(18))
    for r, (label, visits) in enumerate(rows):
        y = 40 + r * (TILE + CAP + PAD)
        for k, line in enumerate(label.split("\n")):
            d.text((PAD, y + 4 + 16 * k), line, fill=(0, 0, 0), font=font(13))
        for j, v in enumerate(visits):
            x = LEFT + j * (TILE + PAD)
            img.paste(tile_image(v["image_path"]), (x, y))
            hr = v["high_risk"]
            cap = f"t{v['timepoint']} {v['diagnosis'][:18]}" + (" D" if v["dermoscopy"] else "")
            d.text((x, y + TILE + 2), cap, fill=(180, 0, 0) if hr else (0, 0, 0), font=font(12))
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-page", type=int, default=10)
    ap.add_argument("--n-negatives", type=int, default=30)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--lesions-csv", default=None, help="only these lesions (column lesion_id, in this order)")
    ap.add_argument("--top", type=int, default=None, help="with --lesions-csv: the first N rows")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    v = pd.read_pickle(Path(args.cache) / "visits.pkl")
    les = pd.read_pickle(Path(args.cache) / "lesions.pkl").set_index("lesion_id")
    from cv_data import HIGH_RISK_LABELS
    v["high_risk"] = v["Diagnosis"].astype(str).str.strip().str.lower().isin({s.lower() for s in HIGH_RISK_LABELS})
    v["dermoscopy"] = v["has_corresponding_dermoscopy"].astype(str).str.lower().isin({"true", "1", "yes"})
    by_lesion = {lid: g.sort_values("timepoint") for lid, g in v.groupby("lesion_id")}
    max_visits = int(v.groupby("lesion_id").size().max())

    pos = les[les.target == 1].copy()
    pos["later"] = pos.pos_first_high_risk > 0
    pos = pos.sort_values(["later", "participant"])
    rng = np.random.RandomState(args.seed)
    neg = les[les.target == 0]
    neg_pick = list(rng.choice(neg[neg.verified_histopathology].index, size=min(10, int(neg.verified_histopathology.sum())),
                               replace=False))
    neg_pick += list(rng.choice(neg[neg.dermoscopy_linked & ~neg.verified_histopathology].index, size=10, replace=False))
    neg_pick += list(rng.choice(neg[~neg.dermoscopy_linked & ~neg.verified_histopathology].index,
                                size=args.n_negatives - 20, replace=False))

    groups = (("positives", list(pos.index)), ("negatives", neg_pick))
    if args.lesions_csv:
        sel = pd.read_csv(args.lesions_csv)["lesion_id"].tolist()[: args.top]
        groups = (("selected", sel),)
    index = []
    for kind, ids in groups:
        rows = []
        for lid in ids:
            g = by_lesion[lid]
            l = les.loc[lid]
            label = (f"{lid}\n{l.participant}\n{len(g)} visits, cohort {l.cohort}\n"
                     f"first high-risk visit: {int(l.pos_first_high_risk) + 1 if l.target else '-'}\n"
                     f"histopathology: {'yes' if l.verified_histopathology else 'no'}")
            visits = [{"image_path": r.image_path, "timepoint": int(r.timepoint), "diagnosis": str(r.Diagnosis),
                       "high_risk": bool(r.high_risk), "dermoscopy": bool(r.dermoscopy)} for r in g.itertuples()]
            rows.append((label, visits))
            index.append({"sheet": kind, "lesion_id": lid, "participant": l.participant, "n_visits": len(g),
                          "target": int(l.target), "first_high_risk_visit_index": int(l.pos_first_high_risk),
                          "diagnoses": " | ".join(str(x) for x in g.Diagnosis),
                          "dermoscopy_visits": " | ".join("D" if d else "-" for d in g.dermoscopy)})
        for p in range(0, len(rows), args.per_page):
            k = p // args.per_page + 1
            title = (f"{kind} {p + 1}-{min(p + args.per_page, len(rows))} of {len(rows)}: per-visit diagnosis "
                     "(red = high-risk), D = linked dermoscopy")
            sheet(rows[p:p + args.per_page], title, max_visits).save(out / f"{kind}_{k:02d}.png", optimize=True)
    pd.DataFrame(index).to_csv(out / "sheet_index.csv", index=False)
    print(f"{len(pos)} positives, {len(neg_pick)} negatives -> {out}")


if __name__ == "__main__":
    main()
