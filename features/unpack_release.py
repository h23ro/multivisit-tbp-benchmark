#!/usr/bin/env python3
"""Feature files of the pipeline from the feature files of the GitHub release, without a GPU.

The release (README, "Extracted features") holds the PanDerm embeddings, the DermLIP concept scores, control
prompt scores and image embeddings, and the DINOv2 features of the UQ tiles of lesions imaged at two or more
timepoints, of the augmented tiles, and of the SDDI1 images. Its keys are image paths relative to the dataset:
UQ tiles from "Tile Images/" on, augmented tiles and SDDI1 images by file name. This script matches them with
the image paths of your own tables and writes the files that the GPU steps of scripts/01_prepare_data.sh
write, in the same formats, so that the rest of the pipeline runs unchanged.
scripts/01_prepare_data_from_release.sh calls it at the right points:

  check   verify the downloaded files against SHA256SUMS
  uq      after data_prep/build_uq_table.py: features/uq/panderm_embeddings.csv and
          features/dermlip_scores/uq/<name>__openai.npz, for the image_path column of the tile table
  aug     after the augmented tiles are made (data_prep/list_augmented_images.py):
          features/uq_aug/panderm_embeddings_augmented.csv, features/dermlip_scores/{uq_aug,uq_all}/<name>__openai.npz
          and features/dinov2/uq_all/dinov2_embedding.npz
  sddi1   features/sddi1/embeddings_sddi1.csv, features/sddi1/images_sddi1.csv and
          features/dermlip_scores/sddi1/<name>__openai.npz, for the images of the SDDI1 image folder

As in compute_concept_scores.py, TBP_IMAGE_ROOT (if set) is removed from the keys of the npz files.
"""
import argparse
import csv
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

NAMES = (["concepts_v1", "concepts_v2"] + [f"prompts_random_{i}" for i in range(5)]
         + [f"prompts_nonderm_{i}" for i in range(5)] + ["dermlip_embedding"])
TILES = "Tile Images/"
IMAGE_ROOT = os.environ.get("TBP_IMAGE_ROOT", "").rstrip("/")
IMAGE_ROOT = IMAGE_ROOT + "/" if IMAGE_ROOT else ""


def image_key(path: object) -> str:
    s = str(path)
    return (s.replace(IMAGE_ROOT, "") if IMAGE_ROOT else s).replace("\\", "/").strip()


def tile_key(path: str):
    """Release key of a tile: its path from the "Tile Images/" folder of the UQ release on."""
    s = path.replace("\\", "/").strip()
    i = s.rfind("/" + TILES)
    if i >= 0:
        return s[i + 1:]
    return s if s.startswith(TILES) else None


def file_name(path: str) -> str:
    return path.replace("\\", "/").strip().rsplit("/", 1)[-1]


def load(release: Path, name: str) -> dict:
    path = release / f"{name}.npz"
    if not path.is_file():
        sys.exit(f"{path} is missing: download it from the release (README, 'Extracted features')")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def read_paths(csv_path: str, column: str = "image_path") -> list:
    return pd.read_csv(csv_path, usecols=[column], dtype={column: str}, low_memory=False)[column].tolist()


def release_rows(release_keys: np.ndarray, paths: list, key_of, what: str) -> np.ndarray:
    """Row of the release for every path, -1 where the release has no features for it."""
    pos = {str(k): i for i, k in enumerate(release_keys)}
    rows = np.array([pos.get(key_of(p), -1) if isinstance(p, str) else -1 for p in paths], dtype=np.int64)
    used = len(set(rows[rows >= 0].tolist()))
    print(f"{what}: {int((rows >= 0).sum()):,} of {len(paths):,} listed paths have features; "
          f"{len(release_keys) - used:,} of {len(release_keys):,} released images are not listed", flush=True)
    return rows


def distinct(paths: list, rows: np.ndarray):
    """Distinct image keys of the paths that have features, in order of appearance, with their release rows."""
    keys, idx, seen = [], [], set()
    for p, r in zip(paths, rows):
        if r < 0:
            continue
        k = image_key(p)
        if k not in seen:
            seen.add(k)
            keys.append(k)
            idx.append(r)
    return keys, np.array(idx, dtype=np.int64)


def write_list_csv(out: Path, paths: list, rows: np.ndarray, X: np.ndarray) -> None:
    """CSV as written by extract_panderm_embeddings.py: one row per listed readable image (image_path, embedding)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "embedding"])
        for p, r in zip(paths, rows):
            if r >= 0:
                writer.writerow([p, X[r].tolist()])
    print(f"  wrote {out}", flush=True)


def write_scores(out_dir: Path, keys: list, arrays: dict) -> None:
    """One npz per prompt set and the DermLIP embeddings, as written by compute_concept_scores.py."""
    out_dir.mkdir(parents=True, exist_ok=True)
    k = np.array(keys, dtype=str)
    for name in NAMES:
        np.savez_compressed(out_dir / f"{name}__openai.npz", keys=k, X=arrays[name])
    print(f"  wrote {out_dir}/<name>__openai.npz ({len(keys):,} images)", flush=True)


def cmd_check(a) -> None:
    sums = a.release / "SHA256SUMS"
    if not sums.is_file():
        sys.exit(f"{sums} is missing: download it from the release")
    ok = True
    for line in sums.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        path = a.release / name.strip()
        if not path.is_file():
            print(f"  missing   {name}")
            ok = False
            continue
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
        good = h.hexdigest() == digest
        ok = ok and good
        print(f"  {'ok' if good else 'MISMATCH':9} {name}", flush=True)
    if not ok:
        sys.exit("the release files are incomplete or damaged: download them again")


def cmd_uq(a) -> None:
    table = read_paths(a.table, a.column)
    pan = load(a.release, "panderm_uq")
    rows = release_rows(pan["keys"], table, tile_key, "UQ tiles")
    write_list_csv(a.out / "uq/panderm_embeddings.csv", table, rows, pan["X"])
    der = load(a.release, "dermlip_uq")
    assert np.array_equal(der["keys"], pan["keys"]), "panderm_uq and dermlip_uq list different images"
    keys, idx = distinct(table, rows)
    write_scores(a.out / "dermlip_scores/uq", keys, {n: der[n][idx] for n in NAMES})


def cmd_aug(a) -> None:
    table, aug = read_paths(a.table, a.column), read_paths(a.list)
    pan = load(a.release, "panderm_uq_aug")
    rows_a = release_rows(pan["keys"], aug, file_name, "augmented tiles")
    write_list_csv(a.out / "uq_aug/panderm_embeddings_augmented.csv", aug, rows_a, pan["X"])
    der_u, der_a = load(a.release, "dermlip_uq"), load(a.release, "dermlip_uq_aug")
    rows_u = release_rows(der_u["keys"], table, tile_key, "UQ tiles")
    ku, iu = distinct(table, rows_u)
    ka, ia = distinct(aug, rows_a)
    write_scores(a.out / "dermlip_scores/uq_aug", ka, {n: der_a[n][ia] for n in NAMES})
    write_scores(a.out / "dermlip_scores/uq_all", ku + ka,
                 {n: np.concatenate([der_u[n][iu], der_a[n][ia]]) for n in NAMES})
    # DINOv2: distinct paths of the table, then of the list, as in extract_dinov2_features.py
    dino_u, dino_a = load(a.release, "dinov2_uq"), load(a.release, "dinov2_uq_aug")
    assert np.array_equal(dino_u["keys"], der_u["keys"]) and np.array_equal(dino_a["keys"], der_a["keys"])
    paths, X, seen = [], [], set()
    for plist, rows, Xr in ((table, rows_u, dino_u["X"]), (aug, rows_a, dino_a["X"])):
        for p, r in zip(plist, rows):
            if r < 0:
                continue
            q = p.strip().replace("\\", "/")
            if q not in seen:
                seen.add(q)
                paths.append(q)
                X.append(Xr[r])
    out = a.out / "dinov2/uq_all/dinov2_embedding.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, keys=np.array(paths, dtype=str), X=np.stack(X).astype(np.float32))
    print(f"  wrote {out} ({len(paths):,} images)", flush=True)


def cmd_sddi1(a) -> None:
    pan, der = load(a.release, "panderm_sddi1"), load(a.release, "dermlip_sddi1")
    assert np.array_equal(der["keys"], pan["keys"]), "panderm_sddi1 and dermlip_sddi1 list different images"
    paths = [str(a.images / str(k)) for k in pan["keys"]]
    missing = [p for p in paths if not Path(p).is_file()]
    if missing:
        print(f"  note: {len(missing)} of {len(paths)} images are not in {a.images} (first: {missing[0]})")
    order = sorted(range(len(paths)), key=paths.__getitem__)  # extract_panderm_folder.py sorts the paths
    paths = [paths[i] for i in order]
    out = a.out / "sddi1"
    out.mkdir(parents=True, exist_ok=True)
    emb = pd.DataFrame(pan["X"][order])
    emb.columns = [f"emb_{i}" for i in range(emb.shape[1])]
    pd.concat([pd.DataFrame({"image_path": paths}), emb], axis=1).to_csv(out / "embeddings_sddi1.csv", index=False)
    pd.DataFrame({"image_path": paths}).to_csv(out / "images_sddi1.csv", index=False)
    print(f"  wrote {out}/embeddings_sddi1.csv and images_sddi1.csv ({len(paths)} images)", flush=True)
    write_scores(a.out / "dermlip_scores/sddi1", [image_key(p) for p in paths], {n: der[n][order] for n in NAMES})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("check", cmd_check), ("uq", cmd_uq), ("aug", cmd_aug), ("sddi1", cmd_sddi1)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--release", type=Path, required=True, help="folder with the downloaded release files")
        if name != "check":
            p.add_argument("--out", type=Path, default=Path("features"), help="features folder (default: features)")
        if name in ("uq", "aug"):
            p.add_argument("--table", required=True, help="tables/multimodal_longitudinal_table_v2.csv")
            p.add_argument("--column", default="image_path", help="image-path column of the table")
        if name == "aug":
            p.add_argument("--list", required=True, help="features/uq_aug/augmented_images.csv")
        if name == "sddi1":
            p.add_argument("--images", type=Path, required=True, help="image folder of SDDI1")
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
