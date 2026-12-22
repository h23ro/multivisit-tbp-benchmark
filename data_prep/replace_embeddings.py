"""Replace the 'embedding' field of a table with the vectors of embedding files, matched by image path.

Every row is copied verbatim except its 'embedding' field, which gets the vector of the same image from
the given embedding files (CSV with image_path and embedding, as written by
features/extract_panderm_embeddings.py). Rows whose image has no vector (tiles missing on disk) are
dropped and listed in the JSON report. The line ending of the source table is kept.

Used to give the augmented table (data_prep/augment_positives.py, then clean_dataset.py) the PanDerm
vectors of its original and augmented images:

    python data_prep/replace_embeddings.py --table final_uq_dataset_clean.csv \
        --vectors panderm_embeddings.csv panderm_embeddings_augmented.csv --out FINAL_UQ_DATASET.csv

If the table holds absolute image paths and the embedding files paths relative to a data folder, set
TBP_IMAGE_ROOT to that folder: it is removed from the table's paths before they are matched.
"""
import argparse
import csv
import json
import os
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--table", required=True, help="source table (CSV with image_path and embedding)")
parser.add_argument("--vectors", nargs="+", required=True, help="embedding files (CSV with image_path, embedding)")
parser.add_argument("--out", required=True, help="output table")
parser.add_argument("--report", help="JSON report (default: the output name with .report.json)")
args = parser.parse_args()

R = os.environ.get("TBP_IMAGE_ROOT", "").rstrip("/")
R = R + "/" if R else ""

csv.field_size_limit(sys.maxsize)


def key(path: str) -> str:
    """Same normalization as build_final_uq_dataset.py: drop the data-folder prefix, strip spaces."""
    return (path.replace(R, "") if R else path).strip()


vectors = {}
for path in args.vectors:
    with open(path, newline="") as handle:
        reader = csv.reader(handle)
        assert next(reader) == ["image_path", "embedding"], path
        for image_path, embedding in reader:
            vectors.setdefault(image_path.strip(), embedding)  # repeated images have identical vectors
print(f"vectors: {len(vectors):,} images")

src, out = args.table, args.out
with open(src, "rb") as handle:
    first_line = handle.readline()
terminator = "\r\n" if first_line.endswith(b"\r\n") else "\n"
kept, dropped = 0, []
with open(src, newline="") as fin, open(out, "w", newline="") as fout:
    reader = csv.reader(fin)
    writer = csv.writer(fout, lineterminator=terminator)
    header = next(reader)
    image_col, emb_col = header.index("image_path"), header.index("embedding")
    writer.writerow(header)
    for row in reader:
        vector = vectors.get(key(row[image_col]))
        if vector is None:
            dropped.append(row[image_col])
            continue
        row[emb_col] = vector
        writer.writerow(row)
        kept += 1
report = {out: {"source": src, "rows_kept": kept, "rows_dropped": len(dropped), "dropped_images": dropped}}
print(f"{out}: kept {kept:,} rows, dropped {len(dropped)} (no vector); line ending {terminator!r}")

with open(args.report or os.path.splitext(out)[0] + ".report.json", "w") as handle:
    json.dump(report, handle, indent=2)
