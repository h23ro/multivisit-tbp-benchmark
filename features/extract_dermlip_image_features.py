#!/usr/bin/env python3
"""Extract DermLIP (PanDerm-base-w-PubMed-256) image features for a list of images.

The concept scores are computed from these features (see compute_concept_scores.py), so the
image tower runs once and any prompt set can be scored afterwards without the GPU.

The script builds only the vision tower of DermLIP with the Derm1M fork of open_clip and loads
the "visual.*" tensors of the checkpoint with strict=True, so a wrong or partial checkpoint stops
the run instead of leaving random weights.

Each image is resized and cropped exactly as open_clip's evaluation transform does
(shortest side to 224, bicubic, centre crop, RGB). The checkpoint's Hugging Face repository is
gated, so its preprocessing config could not be read; features are therefore written for the two
candidate normalizations (ImageNet and OpenAI-CLIP statistics). With --stored,
compute_concept_scores.py compares both with scores computed by Derm1M's concept-annotation code; the
OpenAI-CLIP statistics reproduce them (largest difference 6e-6), and all results use them.

Outputs, for --out-dir D:
  D/features_imagenet.npy, D/features_openai.npy   float32 [n_images, 512], raw encode_image output
  D/index.csv                                        row -> image_path (as given in the list)
  D/unreadable.csv                                   images that are missing or cannot be decoded
  D/extraction_record.json                           checkpoint hash, tensors loaded, counts, versions
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True  # same setting as Derm1M's concept_annotation/dataset.py

NORMALIZATIONS = {
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "openai": ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
}


def sha256_of(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def read_image_list(list_csv: Path, column: str) -> list[str]:
    df = pd.read_csv(list_csv, usecols=[column], dtype=str)
    paths = df[column].dropna().map(lambda s: s.strip().replace("\\", "/")).tolist()
    seen, ordered = set(), []
    for p in paths:
        if p not in seen:
            seen.add(p)
            ordered.append(p)
    return ordered


class ImageList(torch.utils.data.Dataset):
    def __init__(self, paths, root: Path, transform):
        self.paths = paths
        self.root = root
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        rel = self.paths[idx]
        full = Path(rel) if os.path.isabs(rel) else self.root / rel
        try:
            with Image.open(full) as im:
                x = self.transform(im)
            return idx, x, ""
        except Exception as exc:  # missing or undecodable file: reported, row left as NaN
            return idx, None, f"{type(exc).__name__}: {exc}"


def collate(batch):
    ok = [(i, x) for i, x, err in batch if x is not None]
    bad = [(i, err) for i, x, err in batch if x is None]
    idx = torch.tensor([i for i, _ in ok], dtype=torch.long)
    xs = torch.stack([x for _, x in ok]) if ok else torch.empty(0)
    return idx, xs, bad


def build_visual(derm1m_root: Path, checkpoint: Path):
    sys.path.insert(0, str(derm1m_root / "src"))
    sys.path.insert(0, str(derm1m_root))
    from src.open_clip.utils import call_PanDerm_base_visual  # noqa: E402
    from src.open_clip.transform import image_transform  # noqa: E402

    visual = call_PanDerm_base_visual(None, linear_prob=False)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    vis = {k[len("visual."):]: v for k, v in state.items() if k.startswith("visual.")}
    expected = visual.state_dict()
    # strict=True raises on any missing, unexpected or mis-shaped tensor
    visual.load_state_dict(vis, strict=True)
    n_values = int(sum(v.numel() for v in vis.values()))
    record = {
        "visual_tensors_in_checkpoint": len(vis),
        "visual_tensors_in_model": len(expected),
        "visual_values_loaded": n_values,
        "strict": True,
        "other_checkpoint_tensors": sorted({k.split(".")[0] for k in state if not k.startswith("visual.")}),
    }
    # open_clip evaluation transform (shortest side 224, bicubic, centre crop, RGB, ToTensor, Normalize);
    # the final Normalize is dropped and applied on the GPU for each candidate statistic.
    full = image_transform(224, is_train=False)
    steps = list(full.transforms)
    if type(steps[-1]).__name__ != "Normalize":
        raise RuntimeError(f"Unexpected last transform: {steps[-1]}")
    from torchvision.transforms import Compose

    return visual, Compose(steps[:-1]), [repr(s) for s in steps[:-1]], record


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", required=True, help="CSV with the image paths")
    ap.add_argument("--column", default="image_path")
    ap.add_argument("--root", default=".", help="Folder that relative image paths start from")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--checkpoint", required=True, help="DermLIP open_clip_pytorch_model.bin")
    ap.add_argument("--derm1m-root", required=True, help="Derm1M repository (provides src/open_clip and src/CAE)")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = read_image_list(Path(args.list), args.column)
    print(f"{len(paths):,} distinct image paths from {args.list}", flush=True)

    t0 = time.time()
    ckpt = Path(args.checkpoint)
    record = {
        "checkpoint": str(ckpt),
        "checkpoint_bytes": ckpt.stat().st_size,
        "checkpoint_sha256": sha256_of(ckpt),
    }
    visual, transform, transform_steps, load_record = build_visual(Path(args.derm1m_root), ckpt)
    record.update(load_record)
    print(json.dumps(load_record), flush=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    visual = visual.to(device).eval()
    stats = {
        name: (torch.tensor(m, device=device).view(1, 3, 1, 1), torch.tensor(s, device=device).view(1, 3, 1, 1))
        for name, (m, s) in NORMALIZATIONS.items()
    }
    feats = {name: np.full((len(paths), 512), np.nan, dtype=np.float32) for name in NORMALIZATIONS}

    loader = torch.utils.data.DataLoader(
        ImageList(paths, Path(args.root), transform),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        collate_fn=collate,
        shuffle=False,
        pin_memory=(device.type == "cuda"),
    )
    unreadable = []
    done = 0
    with torch.no_grad():
        for b, (idx, xs, bad) in enumerate(loader):
            unreadable.extend(bad)
            if len(idx):
                xs = xs.to(device, non_blocking=True)
                for name, (m, s) in stats.items():
                    y = visual((xs - m) / s)
                    feats[name][idx.numpy()] = y.float().cpu().numpy()
            done += len(idx) + len(bad)
            if b % 50 == 0:
                rate = done / max(time.time() - t0, 1e-6)
                print(f"  {done:,}/{len(paths):,} images ({rate:.0f}/s)", flush=True)

    for name, arr in feats.items():
        np.save(out / f"features_{name}.npy", arr)
    pd.DataFrame({"row": np.arange(len(paths)), "image_path": paths}).to_csv(out / "index.csv", index=False)
    bad_df = pd.DataFrame(
        [{"row": i, "image_path": paths[i], "error": e} for i, e in sorted(unreadable)],
        columns=["row", "image_path", "error"],
    )
    bad_df.to_csv(out / "unreadable.csv", index=False)

    finite = {name: int(np.isfinite(arr).all(axis=1).sum()) for name, arr in feats.items()}
    record.update({
        "list": str(args.list),
        "root": str(Path(args.root).resolve()),
        "n_paths": len(paths),
        "n_unreadable": len(unreadable),
        "n_rows_with_features": finite,
        "transform_before_normalize": transform_steps,
        "normalizations": {k: {"mean": v[0], "std": v[1]} for k, v in NORMALIZATIONS.items()},
        "batch_size": args.batch_size,
        "device": str(device),
        "seconds": round(time.time() - t0, 1),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
    })
    with open(out / "extraction_record.json", "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    print(json.dumps({k: record[k] for k in ("n_paths", "n_unreadable", "n_rows_with_features", "seconds")}), flush=True)
    # exit code 1 if any image could not be read, so a wrapper notices
    sys.exit(1 if unreadable else 0)


if __name__ == "__main__":
    main()
