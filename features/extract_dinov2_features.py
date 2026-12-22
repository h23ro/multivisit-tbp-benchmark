#!/usr/bin/env python3
"""DINOv2 image features: a general-domain reference encoder without dermatology pretraining.

The pretraining data of PanDerm, and of DermLIP whose image tower starts from PanDerm-base, may overlap
with the UQ images. DINOv2 was pretrained on LVD-142M, curated web images, so it serves as a reference
that cannot have seen the UQ tiles.

Model: timm vit_small_patch14_dinov2.lvd142m (ViT-S/14, 384-dimensional class token), weights from a local
safetensors file. The model is built without weights, the file is loaded with strict=True (the position
embedding is resampled from 37x37 to 16x16 patches for 224-pixel input, as timm does), and the run stops if
any tensor is missing, unexpected or left unchanged, so the encoder cannot silently stay random.

Each image: shortest side to 224 (bicubic), centre crop 224, ImageNet normalization, the same geometry as
the PanDerm and DermLIP extractions. Output: one npz with keys (image paths as listed) and X (float32,
[n, 384]), readable by cv_data.CVData.add_keyed_features, plus a JSON record.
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
import timm
import torch
from PIL import Image, ImageFile
from safetensors.torch import load_file
from timm.layers import resample_abs_pos_embed
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True
MODEL = "vit_small_patch14_dinov2.lvd142m"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


class ImageList(torch.utils.data.Dataset):
    def __init__(self, paths, root: Path, transform):
        self.paths, self.root, self.transform = paths, root, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        rel = self.paths[idx]
        full = Path(rel) if os.path.isabs(rel) else self.root / rel
        try:
            with Image.open(full) as im:
                return idx, self.transform(im.convert("RGB")), ""
        except Exception as exc:
            return idx, None, f"{type(exc).__name__}: {exc}"


def collate(batch):
    ok = [(i, x) for i, x, err in batch if x is not None]
    bad = [(i, err) for i, x, err in batch if x is None]
    idx = torch.tensor([i for i, _ in ok], dtype=torch.long)
    return idx, (torch.stack([x for _, x in ok]) if ok else torch.empty(0)), bad


def build_model(weights: Path, img_size: int):
    model = timm.create_model(MODEL, pretrained=False, img_size=img_size, num_classes=0)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    state = load_file(str(weights))
    if "pos_embed" in state and state["pos_embed"].shape != model.pos_embed.shape:
        grid = model.patch_embed.grid_size
        state["pos_embed"] = resample_abs_pos_embed(state["pos_embed"], new_size=grid, num_prefix_tokens=1)
    model.load_state_dict(state, strict=True)  # raises on any missing, unexpected or mis-shaped tensor
    after = model.state_dict()
    unchanged = [k for k in after if torch.equal(after[k], before[k]) and after[k].numel() > 1]
    if unchanged:
        raise RuntimeError(f"tensors left at their random initial values: {unchanged[:5]}")
    return model, {"tensors_loaded": len(state), "values_loaded": int(sum(v.numel() for v in state.values())),
                   "strict": True, "pos_embed_grid": list(model.patch_embed.grid_size)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lists", nargs="+", required=True, help="CSV files with an image_path column")
    ap.add_argument("--column", default="image_path")
    ap.add_argument("--root", default=".")
    ap.add_argument("--weights", required=True, help="model.safetensors of " + MODEL)
    ap.add_argument("--out", required=True, help="output .npz")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=8)
    args = ap.parse_args()

    paths, seen = [], set()
    for lst in args.lists:
        for p in pd.read_csv(lst, usecols=[args.column], dtype=str)[args.column].dropna():
            p = p.strip().replace("\\", "/")
            if p not in seen:
                seen.add(p)
                paths.append(p)
    print(f"{len(paths):,} distinct images", flush=True)
    t0 = time.time()
    weights = Path(args.weights)
    model, load_record = build_model(weights, args.img_size)
    print(json.dumps(load_record), flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    tf = transforms.Compose([transforms.Resize(args.img_size, interpolation=transforms.InterpolationMode.BICUBIC),
                             transforms.CenterCrop(args.img_size), transforms.ToTensor(),
                             transforms.Normalize(MEAN, STD)])
    loader = torch.utils.data.DataLoader(ImageList(paths, Path(args.root), tf), batch_size=args.batch_size,
                                         num_workers=args.num_workers, collate_fn=collate, shuffle=False,
                                         pin_memory=device.type == "cuda")
    X = np.full((len(paths), model.num_features), np.nan, dtype=np.float32)
    unreadable, done = [], 0
    with torch.no_grad():
        for b, (idx, xs, bad) in enumerate(loader):
            unreadable.extend(bad)
            if len(idx):
                X[idx.numpy()] = model(xs.to(device, non_blocking=True)).float().cpu().numpy()
            done += len(idx) + len(bad)
            if b % 100 == 0:
                print(f"  {done:,}/{len(paths):,} ({done / max(time.time() - t0, 1e-6):.0f}/s)", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ok = np.isfinite(X).all(axis=1)
    np.savez(out, keys=np.array(paths, dtype=object)[ok], X=X[ok])
    record = {"model": MODEL, "weights": str(weights), "weights_bytes": weights.stat().st_size,
              "weights_sha256": sha256_of(weights), **load_record, "img_size": args.img_size,
              "transform": [repr(t) for t in tf.transforms], "lists": args.lists, "n_paths": len(paths),
              "n_with_features": int(ok.sum()), "n_unreadable": len(unreadable),
              "unreadable_examples": unreadable[:40], "seconds": round(time.time() - t0, 1),
              "timm": timm.__version__, "torch": torch.__version__, "python": sys.version.split()[0]}
    with open(out.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=1)
    print(json.dumps({k: record[k] for k in ("n_paths", "n_with_features", "n_unreadable", "seconds")}), flush=True)


if __name__ == "__main__":
    main()
