"""Check whether a PanDerm checkpoint really loads into the encoder used for feature extraction.

Why this exists
---------------
PanDerm's ``get_encoder()`` loads the checkpoint with ``strict=False`` and does not report
missing keys. A wrong or wrongly formatted file therefore leaves the encoder at its random
initial weights without any error, and the extraction scripts still write 1,024-dim vectors.

What it checks (independently of how the PanDerm loader renames keys)
--------------------------------------------------------------------
1. The checkpoint file: size, SHA-256, format, tensor names and widths.
2. After ``get_encoder()``: the share of encoder weights that are bit-identical to a tensor
   in the file. This is the decisive test: close to 100% if the file loaded, close to 0% if not.
3. Whether the final LayerNorm still has its untrained values (weight 1, bias 0).
4. The encoder outputs on a few images (or synthetic inputs if no images are given).
5. Optionally, stored embedding CSVs: the untrained-LayerNorm signature (every vector has
   mean 0 and SD 1 across its dimensions), duplicate vectors (a sign that unreadable images
   were replaced by a placeholder), and whether the stored vectors can be reproduced with each
   checkpoint.

Usage
-----
Run it from the folder the extraction scripts were run from (the one containing
``PanDerm/`` and ``checkpoint/``), with the same Python environment:

    python features/check_panderm_checkpoint.py \\
        --checkpoint checkpoint/panderm_ll_data6_checkpoint-499.pth \\
        --image-dir data/sddi1/images \\
        --embeddings-csv features/sddi1/embeddings_sddi1.csv \\
        --json-out panderm_checkpoint_report.json

Several --checkpoint options can be given to compare files.

Stored embeddings only (no torch model or PanDerm code needed):

    python features/check_panderm_checkpoint.py --embeddings-csv tables/initial_uq_dataset.csv --max-rows 2000

Exit code: 0 if no problem was found, 1 if a checkpoint did not load or stored embeddings
show the untrained-LayerNorm signature, 2 on usage errors.

The extraction scripts in this folder import ``load_panderm_encoder()`` from this module, so
they stop with an error instead of extracting features from an encoder whose weights did not load.
``extract_panderm_embeddings.py``, which resumes interrupted runs, also calls ``start_or_resume_output()``,
so it never appends embeddings to an output that was made with other weights.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import io
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

LOADED_FRACTION_OK = 0.95      # share of encoder weight elements that must come from the file
LN_MEAN_TOL = 1e-4             # |per-vector mean| below this ...
LN_STD_TOL = 1e-3              # ... and |per-vector SD - 1| below this = untrained final LayerNorm
REPRODUCED_COSINE = 0.999      # stored vs recomputed vectors count as identical above this
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
IGNORED_PREFIXES = ("head.", "fc_norm.")  # classifier head / unused pooling norm: never in pretraining files


# ----------------------------------------------------------------------------- helpers

def section(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def fmt_range(values) -> str:
    return f"[{float(np.min(values)):.6g}, {float(np.max(values)):.6g}]"


_SHA256_CACHE: dict = {}


def sha256_of(path: Path, chunk: int = 1 << 24) -> str:
    """SHA-256 of a file, remembered per path, size and modification time (asking again is free)."""
    path = Path(path).resolve()
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _SHA256_CACHE:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(chunk), b""):
                digest.update(block)
        _SHA256_CACHE[key] = digest.hexdigest()
    return _SHA256_CACHE[key]


def flatten_tensors(obj, prefix: str = ""):
    """Yield (name, tensor) for every tensor inside a (possibly nested) checkpoint object."""
    import torch

    if torch.is_tensor(obj):
        yield prefix, obj
    elif isinstance(obj, dict):
        for key, value in obj.items():
            yield from flatten_tensors(value, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(obj, (list, tuple)):
        for index, value in enumerate(obj):
            yield from flatten_tensors(value, f"{prefix}.{index}" if prefix else str(index))


def tensor_fingerprint(tensor):
    """Shape + hash of the float32 values; None for non-floating tensors."""
    import torch

    tensor = tensor.detach()
    if not torch.is_floating_point(tensor):
        return None
    array = tensor.to(torch.float32).contiguous().cpu().numpy()
    return tuple(array.shape), hashlib.blake2b(array.tobytes(), digest_size=16).hexdigest()


def vector_stats(matrix) -> dict:
    """Per-vector mean/SD across dimensions and the mean pairwise cosine similarity."""
    X = np.asarray(matrix, dtype=np.float64)
    means = X.mean(axis=1)
    sds = X.std(axis=1)
    signature = bool(np.all(np.abs(means) < LN_MEAN_TOL) and np.all(np.abs(sds - 1.0) < LN_STD_TOL))
    result = {
        "n_vectors": int(X.shape[0]),
        "dim": int(X.shape[1]),
        "per_vector_mean_range": [float(means.min()), float(means.max())],
        "per_vector_sd_range": [float(sds.min()), float(sds.max())],
        "untrained_layernorm_signature": signature,
    }
    if X.shape[0] > 1:
        Xn = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)
        upper = np.triu_indices(X.shape[0], 1)
        result["mean_pairwise_cosine"] = float((Xn @ Xn.T)[upper].mean())
    return result


def print_vector_stats(stats: dict, indent: str = "  ") -> None:
    print(f"{indent}vectors: {stats['n_vectors']}  dim: {stats['dim']}")
    print(f"{indent}per-vector mean across dims: {fmt_range(stats['per_vector_mean_range'])}")
    print(f"{indent}per-vector SD across dims:   {fmt_range(stats['per_vector_sd_range'])}")
    if "mean_pairwise_cosine" in stats:
        print(f"{indent}mean pairwise cosine: {stats['mean_pairwise_cosine']:.4f}")
    if stats["untrained_layernorm_signature"]:
        print(f"{indent}-> every vector has mean 0 and SD 1: the final LayerNorm had its untrained values")
    else:
        print(f"{indent}-> no untrained-LayerNorm signature")


def cosine_rows(A, B):
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    A = A / np.clip(np.linalg.norm(A, axis=1, keepdims=True), 1e-12, None)
    B = B / np.clip(np.linalg.norm(B, axis=1, keepdims=True), 1e-12, None)
    return (A * B).sum(axis=1)


def resolve_image(path_value, image_root):
    if path_value is None or str(path_value).strip() in ("", "nan"):
        return None
    candidate = Path(str(path_value).strip().replace("\\", "/"))
    if not candidate.is_absolute() and image_root:
        candidate = Path(image_root) / candidate
    return candidate if candidate.exists() else None


# ----------------------------------------------------------------------------- checkpoint file

def guess_format(names) -> str:
    has = lambda prefix: any(n.startswith(prefix) for n in names)  # noqa: E731
    if has("visual.") and (has("text.") or has("transformer.") or "logit_scale" in names
                           or has("token_embedding")):
        return ("OpenCLIP image-text model (CLIP/DermLIP style: 'visual.*' and text-tower keys). "
                "This is not a PanDerm-Large encoder checkpoint.")
    if any("encoder." in n for n in names) and any("blocks." in n for n in names):
        return "ViT pretraining checkpoint with 'encoder.*' keys (PanDerm/CAE style)"
    if has("blocks.") or has("model.blocks."):
        return "plain ViT state dict ('blocks.*' keys)"
    return "unknown"


def describe_checkpoint(path: Path, allow_unsafe: bool):
    import torch

    info = {"path": str(path), "exists": path.exists()}
    if not path.exists():
        return info, None
    stat = path.stat()
    info["size_mb"] = round(stat.st_size / 2 ** 20, 1)
    info["modified"] = time.strftime("%Y-%m-%d %H:%M", time.localtime(stat.st_mtime))
    print(f"  file: {path}  ({info['size_mb']} MB, modified {info['modified']})")
    print("  computing SHA-256 ...", flush=True)
    info["sha256"] = sha256_of(path)
    print(f"  sha256: {info['sha256']}")
    try:
        raw = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001
        info["safe_load_error"] = f"{type(exc).__name__}: {exc}"
        print(f"  torch.load(weights_only=True) failed: {info['safe_load_error'][:300]}")
        if not allow_unsafe:
            print("  (rerun with --allow-unsafe-load to retry with weights_only=False, trusted files only)")
            return info, None
        raw = torch.load(path, map_location="cpu", weights_only=False)
        info["loaded_unsafely"] = True
    info["top_level_type"] = type(raw).__name__
    if isinstance(raw, dict):
        info["top_level_keys"] = [str(k) for k in list(raw.keys())[:12]]
        info["n_top_level_keys"] = len(raw)
        wrappers = [w for w in ("model", "state_dict", "module", "teacher", "student") if w in raw]
        info["wrapper_keys"] = wrappers
    tensors = list(flatten_tensors(raw))
    names = [name for name, _ in tensors]
    info["n_tensors"] = len(tensors)
    info["n_elements"] = int(sum(t.numel() for _, t in tensors))
    info["name_prefixes"] = dict(Counter(n.split(".")[0] for n in names).most_common(8))
    info["example_tensor_names"] = names[:6]
    info["format_guess"] = guess_format(names)
    widths = {}
    for name, tensor in tensors:
        leaf = name.split(".")[-1]
        if leaf in ("cls_token", "class_embedding", "pos_embed", "positional_embedding") and tensor.dim() >= 1:
            widths[name] = list(tensor.shape)
    info["token_widths"] = dict(list(widths.items())[:6])

    print(f"  top level: {info['top_level_type']}"
          + (f" with {info.get('n_top_level_keys')} keys, first: {info.get('top_level_keys')[:5]}" if isinstance(raw, dict) else ""))
    print(f"  tensors: {info['n_tensors']}  elements: {info['n_elements']:,} (~{info['n_elements'] / 1e6:.0f}M)")
    print(f"  name prefixes: {info['name_prefixes']}")
    print(f"  example names: {info['example_tensor_names']}")
    if widths:
        print(f"  token embeddings (shape): {info['token_widths']}")
    print(f"  format guess: {info['format_guess']}")
    return info, raw


# ----------------------------------------------------------------------------- loading test

def build_encoder(panderm_dir: str, model_name: str, checkpoint: Path):
    """Build the encoder exactly as the extraction scripts do (PanDerm's get_encoder)."""
    folder = str(Path(panderm_dir).resolve())
    if folder not in sys.path:
        sys.path.insert(0, folder)
    from models import get_encoder  # PanDerm/classification/models

    class Args:  # the extraction scripts pass only this attribute
        pretrained_checkpoint = str(checkpoint)

    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):  # get_encoder prints the whole model
        model, transform = get_encoder(Args(), model_name=model_name)
    model.eval()
    return model, transform


def weights_found_in_file(model, raw) -> dict:
    """Share of the encoder's floating-point weights that are bit-identical to a tensor in the file."""
    import torch

    file_prints = {fp for _, tensor in flatten_tensors(raw) if (fp := tensor_fingerprint(tensor))}
    n_tensors = n_found = 0
    elements = found_elements = 0
    missing = []
    for name, tensor in model.state_dict().items():
        if not torch.is_floating_point(tensor) or name.startswith(IGNORED_PREFIXES):
            continue
        n_tensors += 1
        elements += tensor.numel()
        if tensor_fingerprint(tensor) in file_prints:
            n_found += 1
            found_elements += tensor.numel()
        else:
            missing.append(name)
    return {
        "encoder_tensors": n_tensors,
        "encoder_tensors_found_in_file": n_found,
        "fraction_of_weight_elements_found": found_elements / max(elements, 1),
        "examples_not_found": missing[:8],
    }


def name_diagnostic(model, raw) -> dict:
    """Why it failed: compare names/shapes, assuming the loader renames 'encoder.' to ''."""
    import torch

    state = model.state_dict()
    sub = raw
    unwrapped = None
    for wrapper in ("model", "state_dict", "module"):
        if isinstance(sub, dict) and isinstance(sub.get(wrapper), dict):
            sub, unwrapped = sub[wrapper], wrapper
            break
    renamed = {}
    if isinstance(sub, dict):
        renamed = {str(k).replace("encoder.", ""): v for k, v in sub.items() if torch.is_tensor(v)}
    same_name = [k for k in state if k in renamed]
    same_shape = [k for k in same_name if tuple(renamed[k].shape) == tuple(state[k].shape)]
    return {
        "unwrapped_key": unwrapped,
        "model_keys": len(state),
        "file_keys_after_renaming": len(renamed),
        "same_name": len(same_name),
        "same_name_and_shape": len(same_shape),
        "example_model_keys": list(state)[:4],
        "example_file_keys": list(renamed)[:4],
    }


def load_panderm_encoder(checkpoint, model_name: str = "PanDerm_Large_LP",
                         min_fraction: float = LOADED_FRACTION_OK):
    """Drop-in replacement for ``get_encoder(Args(), model_name=...)`` that refuses a checkpoint
    that did not load.

    PanDerm's loader ignores the keys it cannot match. This function builds the encoder with
    PanDerm's ``get_encoder()``, then compares its weights with the tensors in the file and raises
    RuntimeError when less than ``min_fraction`` of the weight values come from the file.
    PanDerm's ``models`` package must already be on sys.path. Returns (model, eval_transform).
    """
    import torch

    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(
            f"PanDerm checkpoint not found: {path}. Download the official PanDerm-Large checkpoint "
            "(panderm_ll_data6_checkpoint-499.pth, linked from the PanDerm README) or point the "
            "PANDERM_CHECKPOINT environment variable to it."
        )
    from models import get_encoder  # PanDerm/classification/models

    class Args:
        pretrained_checkpoint = str(path)

    model, transform = get_encoder(Args(), model_name=model_name)
    raw = torch.load(path, map_location="cpu", weights_only=True)
    found = weights_found_in_file(model, raw)
    del raw
    share = found["fraction_of_weight_elements_found"]
    if share < min_fraction:
        raise RuntimeError(
            f"Only {100 * share:.1f}% of the '{model_name}' weight values were found in {path}. "
            "PanDerm's get_encoder() silently left the rest at their random initial values, so the "
            "embeddings would come from an untrained network. Use the official PanDerm-Large checkpoint "
            "(panderm_ll_data6_checkpoint-499.pth) and run features/check_panderm_checkpoint.py for "
            f"details. Weights not found, e.g.: {found['examples_not_found'][:4]}"
        )
    print(f"PanDerm weights verified: {100 * share:.1f}% of the encoder's weight values come from {path}")
    print(f"  checkpoint sha256: {sha256_of(path)}")
    norm = final_norm_status(model)
    if norm.get("found") and norm["weight_all_ones"] and norm["bias_all_zeros"]:
        print("  note: the file has no weights for the final LayerNorm, which keeps its default values")
    return model, transform


def start_or_resume_output(output_csv, checkpoint, model_name: str = "PanDerm_Large_LP") -> bool:
    """For an extraction that appends to its output and resumes it after an interruption.

    A new output gets <output name>_checkpoint.json beside it, with the checkpoint's SHA-256 and the
    model name. An existing output is resumed only if that record matches this run. Otherwise the
    run stops, because resuming would mix embeddings from different weights in one file.
    Returns True when the run resumes an existing output, False when it starts a new one.
    """
    output = Path(output_csv)
    record_path = output.with_name(output.stem + "_checkpoint.json")
    record = {
        "checkpoint_sha256": sha256_of(Path(checkpoint)),
        "checkpoint_file": str(checkpoint),
        "model_name": model_name,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if not output.exists():
        record_path.parent.mkdir(parents=True, exist_ok=True)
        record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        return False

    start_new = f"To start a new extraction, move or rename {output} (and {record_path.name}, if present)."
    if not record_path.is_file():
        sys.exit(f"{output} exists, but there is no {record_path.name} saying which checkpoint made it "
                 f"(the file is older than this check). Resuming could mix its embeddings with new ones. "
                 f"{start_new}")
    try:
        saved = json.loads(record_path.read_text(encoding="utf-8"))
        made_with = (saved["checkpoint_sha256"], saved["model_name"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"Cannot read {record_path} ({type(exc).__name__}: {exc}). {start_new}")
    if made_with != (record["checkpoint_sha256"], model_name):
        other_file = saved["checkpoint_sha256"] != record["checkpoint_sha256"]
        hint = " Or set PANDERM_CHECKPOINT to the checkpoint that made it." if other_file else ""
        sys.exit(f"{output} was made with {saved['model_name']} from {saved.get('checkpoint_file')} "
                 f"(sha256 {saved['checkpoint_sha256']}), but this run uses {model_name} from {checkpoint} "
                 f"(sha256 {record['checkpoint_sha256']}). Resuming would mix embeddings from different "
                 f"weights. {start_new}{hint}")
    return True


def final_norm_status(model) -> dict:
    import torch

    state = model.state_dict()
    weight, bias = state.get("norm.weight"), state.get("norm.bias")
    if weight is None:
        return {"found": False}
    return {
        "found": True,
        "weight_all_ones": bool(torch.all(weight == 1)),
        "bias_all_zeros": bool(bias is not None and torch.all(bias == 0)),
        "weight_mean": float(weight.float().mean()),
        "bias_mean_abs": float(bias.float().abs().mean()) if bias is not None else None,
    }


def encode(model, batch, device):
    import torch

    with torch.no_grad():
        feats = model.forward_features(batch.to(device), is_train=False)
    return feats.float().cpu().numpy()


def load_image_batch(paths, transform):
    import torch
    from PIL import Image

    tensors, used = [], []
    for path in paths:
        try:
            with Image.open(path) as image:
                tensors.append(transform(image.convert("RGB")))
            used.append(str(path))
        except Exception as exc:  # noqa: BLE001
            print(f"    could not read {path}: {exc}")
    return (torch.stack(tensors) if tensors else None), used


# ----------------------------------------------------------------------------- stored embeddings

def read_embeddings_csv(path: Path, max_rows: int):
    import pandas as pd

    header = pd.read_csv(path, nrows=0).columns.tolist()
    emb_cols = [c for c in header if c.startswith("emb_")]
    keep = ["image_path"] if "image_path" in header else []
    if "embedding" in header:
        keep.append("embedding")
    elif emb_cols:
        keep.extend(emb_cols)
    else:
        raise ValueError("no 'embedding' column and no emb_* columns")
    frame = pd.read_csv(path, usecols=keep, nrows=(max_rows or None), low_memory=False)
    if "embedding" in frame.columns:
        frame = frame[frame["embedding"].notna()]
        matrix = np.vstack([
            np.array([float(x) for x in str(s).strip().strip("[]").split(",")], dtype=np.float64)
            for s in frame["embedding"]
        ])
    else:
        matrix = frame[emb_cols].to_numpy(dtype=np.float64)
    paths = frame["image_path"].astype(str).tolist() if "image_path" in frame.columns else [None] * len(frame)
    return matrix, paths


def duplicate_stats(matrix, paths) -> dict:
    groups = defaultdict(list)
    for index, row in enumerate(matrix):
        key = hashlib.blake2b(np.ascontiguousarray(row, dtype=np.float32).tobytes(), digest_size=12).digest()
        groups[key].append(index)
    duplicated = [members for members in groups.values() if len(members) > 1]
    different_images = [m for m in duplicated if len({paths[i] for i in m}) > 1]
    return {
        "rows": int(len(matrix)),
        "distinct_vectors": int(len(groups)),
        "rows_in_duplicate_groups": int(sum(len(m) for m in duplicated)),
        "largest_duplicate_group": int(max((len(m) for m in groups.values()), default=0)),
        "duplicate_groups_with_different_image_paths": int(len(different_images)),
        "example_paths_sharing_one_vector": [paths[i] for i in different_images[0][:4]] if different_images else [],
    }


# ----------------------------------------------------------------------------- main

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Check whether a PanDerm checkpoint really loads (see the module docstring).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--checkpoint", action="append", default=[],
                        help="checkpoint file to test; repeat the option to compare several files")
    parser.add_argument("--panderm-dir", default="PanDerm/classification",
                        help="folder that contains PanDerm's 'models' package (default: %(default)s)")
    parser.add_argument("--model-name", default="PanDerm_Large_LP", help="default: %(default)s")
    parser.add_argument("--images", nargs="*", default=[], help="images for the output check")
    parser.add_argument("--image-dir", default=None, help="folder of images for the output check")
    parser.add_argument("--n-images", type=int, default=8, help="images taken from --image-dir (default: %(default)s)")
    parser.add_argument("--input-size", type=int, default=224,
                        help="side of the synthetic inputs used when no images are given (default: %(default)s)")
    parser.add_argument("--embeddings-csv", action="append", default=[],
                        help="stored embeddings (image_path + embedding, or emb_0..emb_N columns); repeatable")
    parser.add_argument("--image-root", default=None, help="prefix for relative image_path values in the CSVs")
    parser.add_argument("--max-rows", type=int, default=20000,
                        help="rows read from each CSV, 0 = all (default: %(default)s)")
    parser.add_argument("--n-compare", type=int, default=8,
                        help="stored rows re-embedded with each checkpoint (default: %(default)s)")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda (default: %(default)s)")
    parser.add_argument("--allow-unsafe-load", action="store_true",
                        help="retry torch.load with weights_only=False if the safe load fails (trusted files only)")
    parser.add_argument("--json-out", default=None, help="write the findings to this JSON file")
    args = parser.parse_args(argv)
    if not args.checkpoint and not args.embeddings_csv:
        parser.error("give at least one --checkpoint or --embeddings-csv")

    report = {"checkpoints": [], "embeddings_csv": [], "problems": []}

    # Stored embeddings are read first so each checkpoint can try to reproduce them.
    stored = []
    for csv_name in args.embeddings_csv:
        csv_path = Path(csv_name)
        entry = {"path": str(csv_path)}
        try:
            matrix, paths = read_embeddings_csv(csv_path, args.max_rows)
            entry["stats"] = vector_stats(matrix)
            entry["duplicates"] = duplicate_stats(matrix, paths)
            stored.append((entry, matrix, paths))
        except Exception as exc:  # noqa: BLE001
            entry["error"] = f"{type(exc).__name__}: {exc}"
        report["embeddings_csv"].append(entry)

    image_paths = [Path(p) for p in args.images]
    if args.image_dir:
        found = sorted(p for p in Path(args.image_dir).rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
        image_paths += found[: args.n_images]

    if args.checkpoint:
        import torch

        device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                              else ("cpu" if args.device == "auto" else args.device))
        for ckpt_name in args.checkpoint:
            ckpt_path = Path(ckpt_name)
            section(f"CHECKPOINT  {ckpt_path}")
            info, raw = describe_checkpoint(ckpt_path, args.allow_unsafe_load)
            result = {"file": info}
            report["checkpoints"].append(result)
            if not info["exists"]:
                print("  file not found")
                report["problems"].append(f"{ckpt_path}: file not found")
                continue
            if raw is None:
                report["problems"].append(f"{ckpt_path}: could not be read")
                continue

            print(f"\n  building '{args.model_name}' with PanDerm's get_encoder() ...", flush=True)
            try:
                model, transform = build_encoder(args.panderm_dir, args.model_name, ckpt_path)
            except ImportError as exc:
                print(f"  PanDerm code not found ({exc}). Pass --panderm-dir; skipping the loading test.")
                result["load_test"] = "skipped: PanDerm code not found"
                continue
            except Exception as exc:  # noqa: BLE001
                print(f"  get_encoder() raised {type(exc).__name__}: {exc}")
                result["load_test"] = f"get_encoder error: {exc}"
                report["problems"].append(f"{ckpt_path}: get_encoder() raised {type(exc).__name__}")
                continue
            model.to(device)

            found = weights_found_in_file(model, raw)
            result["weights"] = found
            share = found["fraction_of_weight_elements_found"]
            print(f"  encoder weights identical to a tensor in the file: "
                  f"{found['encoder_tensors_found_in_file']} of {found['encoder_tensors']} tensors, "
                  f"{100 * share:.1f}% of weight values")
            if found["examples_not_found"]:
                print(f"  examples not found in the file: {found['examples_not_found'][:5]}")
            names = name_diagnostic(model, raw)
            result["names"] = names
            print(f"  name check (assuming 'encoder.' is stripped{', unwrapped ' + repr(names['unwrapped_key']) if names['unwrapped_key'] else ''}): "
                  f"{names['same_name_and_shape']} of {names['model_keys']} model keys have a file key "
                  f"with the same name and shape")
            print(f"    model keys look like: {names['example_model_keys']}")
            print(f"    file keys look like:  {names['example_file_keys']}")

            norm = final_norm_status(model)
            result["final_norm"] = norm
            if norm["found"]:
                untrained = norm["weight_all_ones"] and norm["bias_all_zeros"]
                print(f"  final LayerNorm: weight mean {norm['weight_mean']:.4f}, |bias| mean "
                      f"{norm['bias_mean_abs']:.4f} -> {'UNTRAINED (1 / 0)' if untrained else 'trained values'}")

            batch, used = (load_image_batch(image_paths, transform) if image_paths else (None, []))
            if batch is None:
                generator = torch.Generator().manual_seed(0)
                batch = torch.randn(4, 3, args.input_size, args.input_size, generator=generator)
                source = "4 synthetic inputs (no images given)"
            else:
                source = f"{len(used)} images"
            feats = encode(model, batch, device)
            result["outputs"] = {"source": source, **vector_stats(feats)}
            print(f"\n  outputs on {source}:")
            print_vector_stats(result["outputs"], indent="    ")

            result["reproduces_stored"] = []
            for entry, matrix, paths in stored:
                picks = [(i, p) for i, p in ((i, resolve_image(p, args.image_root)) for i, p in enumerate(paths)) if p]
                picks = picks[: args.n_compare]
                if not picks:
                    print(f"\n  {entry['path']}: no image_path could be opened (use --image-root); "
                          "reproduction test skipped")
                    continue
                stored_batch, used_paths = load_image_batch([p for _, p in picks], transform)
                if stored_batch is None:
                    continue
                kept = [i for i, p in picks if str(p) in set(used_paths)]
                cos = cosine_rows(encode(model, stored_batch, device), matrix[kept])
                same = bool(cos.min() > REPRODUCED_COSINE)
                result["reproduces_stored"].append({"csv": entry["path"], "n": len(kept),
                                                    "cosine_min": float(cos.min()),
                                                    "cosine_mean": float(cos.mean()), "reproduced": same})
                print(f"\n  re-embedding {len(kept)} rows of {entry['path']}: cosine to stored vectors "
                      f"mean {cos.mean():.4f}, min {cos.min():.4f} -> "
                      f"{'REPRODUCED (stored vectors come from this setup)' if same else 'NOT reproduced'}")

            loaded = share >= LOADED_FRACTION_OK
            result["verdict"] = "LOADED" if loaded else "NOT LOADED"
            print(f"\n  VERDICT: {result['verdict']}")
            if loaded:
                print("  The encoder weights come from this file.")
                if norm.get("found") and norm["weight_all_ones"] and norm["bias_all_zeros"]:
                    print("  Note: the final LayerNorm is untrained, so the file has no weights for it.")
            else:
                print(f"  {100 * (1 - share):.0f}% of the encoder's weight values are not in this file, so "
                      "get_encoder() left them at their random initial values. Embeddings extracted with "
                      "this file are features of an untrained network.")
                report["problems"].append(f"{ckpt_path}: weights not loaded ({100 * share:.1f}% found)")
                not_reproduced = [rep["csv"] for rep in result["reproduces_stored"] if not rep["reproduced"]]
                if not_reproduced:
                    print(f"  Stored vectors this file cannot reproduce: {not_reproduced}. If any of them were "
                          "extracted with this file, they came from random weights too (every run starts "
                          "from new random weights, so they can never be reproduced).")

            del model, raw
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    for entry, matrix, paths in stored:
        section(f"STORED EMBEDDINGS  {entry['path']}")
        stats = entry["stats"]
        print_vector_stats(stats)
        dup = entry["duplicates"]
        print(f"  rows read: {dup['rows']}  distinct vectors: {dup['distinct_vectors']}  "
              f"largest group of identical vectors: {dup['largest_duplicate_group']}")
        if dup["duplicate_groups_with_different_image_paths"]:
            print(f"  {dup['duplicate_groups_with_different_image_paths']} groups of DIFFERENT images share one "
                  f"vector (e.g. unreadable images replaced by a placeholder): {dup['example_paths_sharing_one_vector']}")
        if stats["untrained_layernorm_signature"]:
            report["problems"].append(f"{entry['path']}: untrained-LayerNorm signature in stored embeddings")
    for entry in report["embeddings_csv"]:
        if "error" in entry:
            section(f"STORED EMBEDDINGS  {entry['path']}")
            print(f"  could not read: {entry['error']}")
            report["problems"].append(f"{entry['path']}: could not be read")

    section("SUMMARY")
    if report["problems"]:
        for problem in report["problems"]:
            print(f"  PROBLEM: {problem}")
    else:
        print("  no problem found")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        print(f"\n  findings written to {args.json_out}")
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
