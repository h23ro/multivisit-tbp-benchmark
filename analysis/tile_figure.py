"""Fig. 3 of the paper: tile sequences of four positive lesions, redrawn from the original UQ tiles.

Each row is one lesion, each tile one visit, all tiles shown at the same size (padded to a square).
Under each tile: the time point, and the diagnosis recorded for that visit with "D" when a dermoscopic
image is linked. A red frame marks a visit labelled high-risk. Writes cv_runs/tile_figure/fig_tile_sequences.png.
"""
import os
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

W = os.environ.get("TBP_WORK", ".")  # working folder with cv_cache/ and cv_runs/ (see README)
OUT = Path(W + "/cv_runs/tile_figure"); OUT.mkdir(parents=True, exist_ok=True)
ROWS = [("a", "LESION_813310"), ("b", "LESION_144213"), ("c", "LESION_330197"), ("d", "LESION_632065")]
ABBR = {"atypical melanocytic proliferation": "AMP", "benign": "benign"}
HIGH = "#d62728"      # frame of a visit labelled high-risk
LOW = "#b0b0b0"       # frame of a visit labelled benign
INK, INK2 = "#222222", "#555555"

v = pd.read_pickle(W + "/cv_cache/visits.pkl")
v = v[v["lesion_id"].isin([r[1] for r in ROWS])].sort_values(["lesion_id", "timepoint"])
ncols = int(v.groupby("lesion_id").size().max())

def square(path, size=320):
    im = Image.open(path).convert("RGB")
    s = max(im.size)
    canvas = Image.new("RGB", (s, s), "white")
    canvas.paste(im, ((s - im.size[0]) // 2, (s - im.size[1]) // 2))
    return canvas.resize((size, size), Image.LANCZOS), im.size

plt.rcParams.update({"font.size": 6.5, "text.color": INK})
fig_w, left, right = 3.36, 0.27, 0.03       # inches: column width 85.29 mm; left margin for the row letters
gap_x, label_h, gap_y = 0.06, 0.25, 0.05
tile = (fig_w - left - right - (ncols - 1) * gap_x) / ncols
fig_h = len(ROWS) * (tile + label_h + gap_y) + 0.04
fig = plt.figure(figsize=(fig_w, fig_h))
sizes = []
for i, (letter, lid) in enumerate(ROWS):
    rows = v[v["lesion_id"] == lid]
    y_top = fig_h - 0.04 - i * (tile + label_h + gap_y)
    fig.text(0.04 / fig_w, (y_top - tile / 2) / fig_h, f"({letter})", fontsize=8, fontweight="bold",
             ha="left", va="center")
    for j, (_, r) in enumerate(rows.iterrows()):
        x0 = left + j * (tile + gap_x)
        ax = fig.add_axes([x0 / fig_w, (y_top - tile) / fig_h, tile / fig_w, tile / fig_h])
        img, native = square(r["image_path"]); sizes.append((lid, int(r["timepoint"]), native))
        ax.imshow(img)
        ax.set_xticks([]); ax.set_yticks([])
        high = bool(r["row_high_risk"])
        for side in ax.spines.values():
            side.set_edgecolor(HIGH if high else LOW)
            side.set_linewidth(1.3 if high else 0.6)
        diag = ABBR.get(str(r["Diagnosis"]), str(r["Diagnosis"]))
        derm = ", D" if bool(r["has_corresponding_dermoscopy"]) else ""
        fig.text((x0 + tile / 2) / fig_w, (y_top - tile - 0.03) / fig_h, f"t{int(r['timepoint'])}",
                 ha="center", va="top", fontsize=6.5, color=INK, fontweight="bold")
        fig.text((x0 + tile / 2) / fig_w, (y_top - tile - 0.125) / fig_h, f"{diag}{derm}",
                 ha="center", va="top", fontsize=6.5, color=INK2)
fig.savefig(OUT / "fig_tile_sequences.png", dpi=450)
print("columns", ncols, "tile", round(tile, 3), "figure", fig_w, "x", round(fig_h, 2), "in")
for s in sizes:
    print(*s)
