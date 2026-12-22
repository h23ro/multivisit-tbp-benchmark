#!/usr/bin/env python3
"""DermLIP concept scores from saved image features (extract_dermlip_image_features.py).

Rebuilds the DermLIP text tower (PubMedBERT, mean pooling, context 256) with the Derm1M fork of
open_clip, loads the "text.*" tensors of the checkpoint with strict=True, embeds the prompts of
Derm1M's concept_annotation (6 templates, 6 reference prompts, temperature exp(-4.5944)) and scores
every image from its saved visual features, exactly as concept_annotation/model.py does:

    score = mean over templates of softmax([mean over terms of cos(image, template(term)),
                                            cos(image, reference)] / temperature)[0]

Prompt sets (7 scores each):
  concepts_v1        the terms of Derm1M's ConceptTerms.json (the concept scores used in the paper)
  concepts_v2        the same, with the "streaks" list fixed: the bare terms "regular" and
                     "irregular" become "regular streaks" and "irregular streaks", and the
                     duplicated "pigmented linear extensions" is listed once
  prompts_random_i   7 pseudo-concepts of 3 random vocabulary words each (controls, i = 0..4)
  prompts_nonderm_i  7 everyday objects or scenes, 2 terms each (controls, i = 0..4)

For every feature folder NAME and image normalization NORM it writes OUT/NAME/<set>__NORM.npz and
OUT/NAME/dermlip_embedding__NORM.npz (L2-normalized image features), each with arrays keys (image
path, with the TBP_IMAGE_ROOT prefix removed if that variable is set) and X; --combine joins folders
(e.g. original + augmented UQ tiles). With --stored NAME=CSV it compares concepts_v1 with scores
computed by Derm1M's concept-annotation code for both normalizations; the OpenAI-CLIP statistics
reproduce them (largest difference 6e-6), and all results of the paper use them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

CONCEPTS = ["pigment network", "blue whitish veil", "vascular structures", "pigmentation", "streaks",
            "dots and globules", "regression structure"]
TEMPLATES = ["This is skin image of {}", "This is dermatology image of {}", "This is image of {}",
             "A skin image of {}", "An image of {}, a skin condition.", "{}, a skin disorder, is shown in this image."]
REFERENCES = ["This is skin image", "This is dermatology image", "This is image", "A skin image",
              "An image of a skin condition.", "a skin disorder is shown in this image."]
TEMPERATURE = 1 / np.exp(4.5944)
STREAKS_V2 = ["streaks", "starburst", "linear patterns", "radially oriented linear projections", "regular streaks",
              "irregular streaks", "pigmented linear extensions"]
NONDERM = [
    [["bicycle", "bike"], ["mountain", "mountain landscape"], ["kitchen", "kitchen table"], ["guitar", "acoustic guitar"],
     ["car", "automobile"], ["ocean", "sea waves"], ["book", "printed page"]],
    [["airplane", "aircraft"], ["forest", "pine trees"], ["chair", "wooden chair"], ["piano", "grand piano"],
     ["train", "railway"], ["desert", "sand dunes"], ["newspaper", "printed newspaper"]],
    [["boat", "sailing ship"], ["river", "stream"], ["lamp", "table lamp"], ["violin", "string instrument"],
     ["bus", "city bus"], ["snowy field", "winter landscape"], ["clock", "wall clock"]],
    [["computer", "laptop"], ["garden", "flower garden"], ["window", "glass window"], ["drum", "drum kit"],
     ["truck", "lorry"], ["beach", "sandy shore"], ["bottle", "glass bottle"]],
    [["telephone", "mobile phone"], ["city", "city buildings"], ["door", "wooden door"], ["trumpet", "brass instrument"],
     ["motorcycle", "motorbike"], ["cloudy sky", "clouds"], ["cup", "coffee mug"]],
]
# vocabulary words containing these are not drawn as random words
MEDICAL = ["skin", "lesion", "melan", "pigment", "nev", "naev", "derm", "vascul", "vessel", "cancer", "carcin",
           "tumo", "mole", "globul", "streak", "network", "veil", "regress", "kerat", "basal", "squam", "biops",
           "patholog", "malign", "benign", "cutan", "epiderm", "color", "colour", "brown", "blue", "white", "black",
           "red", "dot", "spot", "line", "scar", "ulcer", "blood", "cell"]
# optional data-folder prefix removed from image paths, so that absolute and relative paths match
IMAGE_ROOT = os.environ.get("TBP_IMAGE_ROOT", "").rstrip("/")
IMAGE_ROOT = IMAGE_ROOT + "/" if IMAGE_ROOT else ""
NORMS = ("imagenet", "openai")


def image_key(path: object) -> str:
    s = str(path)
    return (s.replace(IMAGE_ROOT, "") if IMAGE_ROOT else s).replace("\\", "/").strip()


def sha256_of(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def build_text_tower(derm1m_root: Path, checkpoint: Path, hf_dir: Path):
    sys.path.insert(0, str(derm1m_root / "src"))
    sys.path.insert(0, str(derm1m_root))
    from src.open_clip.model import _build_text_tower  # noqa: E402
    from src.open_clip.tokenizer import HFTokenizer  # noqa: E402

    cfg_files = list((derm1m_root / "src" / "open_clip").rglob("PanDerm-base-w-PubMed-256.json"))
    if len(cfg_files) != 1:
        raise RuntimeError(f"model config not found once: {cfg_files}")
    cfg = json.load(open(cfg_files[0], encoding="utf-8"))
    text_cfg = dict(cfg["text_cfg"])
    record = {"model_config": str(cfg_files[0]), "text_cfg_in_config": dict(text_cfg), "hf_dir": str(hf_dir)}
    # same names as in the config, read from a local copy; architecture from config.json only
    text_cfg.update(hf_model_name=str(hf_dir), hf_tokenizer_name=str(hf_dir), hf_model_pretrained=False)
    text = _build_text_tower(cfg["embed_dim"], text_cfg)
    tokenizer = HFTokenizer(str(hf_dir), context_length=text_cfg["context_length"])

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    sub = {k[len("text."):]: v for k, v in state.items() if k.startswith("text.")}
    expected = text.state_dict()
    dropped = [k for k in sub if k.endswith("position_ids") and k not in expected]  # buffer, not a weight
    for k in dropped:
        sub.pop(k)
    text.load_state_dict(sub, strict=True)  # raises on any missing, unexpected or mis-shaped tensor
    record.update({"text_tensors_loaded": len(sub), "text_tensors_in_model": len(expected),
                   "text_values_loaded": int(sum(v.numel() for v in sub.values())),
                   "dropped_buffers": dropped, "strict": True,
                   "logit_scale_exp": float(state["logit_scale"].exp()) if "logit_scale" in state else None})
    return text, tokenizer, record


def prompt_sets(terms_json: Path, tokenizer) -> Dict[str, Dict[str, List[str]]]:
    terms = json.load(open(terms_json, encoding="utf-8"))
    v1 = {c: list(terms[c]) for c in CONCEPTS}
    v2 = dict(v1, streaks=list(STREAKS_V2))
    sets = {"concepts_v1": v1, "concepts_v2": v2}
    vocab = sorted(t for t in tokenizer.tokenizer.get_vocab()
                   if t.isalpha() and t.islower() and len(t) >= 4 and not any(m in t for m in MEDICAL))
    for i in range(5):
        rng = np.random.RandomState(1000 + i)
        words = rng.choice(vocab, size=(7, 3), replace=False)
        sets[f"prompts_random_{i}"] = {f"random_{i}_{j}": list(map(str, words[j])) for j in range(7)}
    for i, group in enumerate(NONDERM):
        sets[f"prompts_nonderm_{i}"] = {f"nonderm_{i}_{j}": list(t) for j, t in enumerate(group)}
    return sets


@torch.no_grad()
def embed(text, tokenizer, prompts: List[str], device) -> np.ndarray:
    out = []
    for s in range(0, len(prompts), 64):
        z = text(tokenizer(prompts[s:s + 64]).to(device)).float()
        out.append(torch.nn.functional.normalize(z, dim=-1).cpu().numpy())
    return np.concatenate(out)


def scores(img_norm: np.ndarray, targets: List[np.ndarray], ref: np.ndarray, device) -> np.ndarray:
    """img_norm [n, d]; targets: per concept [templates, terms, d]; ref [templates, d] -> [n, concepts]."""
    out = np.full((len(img_norm), len(targets)), np.nan)
    ok = np.isfinite(img_norm).all(axis=1)
    x = torch.from_numpy(img_norm[ok]).to(device)
    r = torch.from_numpy(ref).to(device)
    ref_sim = (x @ r.T).double().cpu().numpy().T  # [templates, n]
    for c, t in enumerate(targets):
        tt = torch.from_numpy(t).to(device)
        tgt = torch.einsum("tkd,nd->tkn", tt, x).mean(dim=1).double().cpu().numpy()  # [templates, n]
        logits = np.stack([tgt, ref_sim]) / TEMPERATURE
        logits -= logits.max(axis=0, keepdims=True)
        e = np.exp(logits)
        out[ok, c] = (e[0] / e.sum(axis=0)).mean(axis=0)
    return out


def compare(new: pd.DataFrame, stored_csv: Path) -> Dict[str, object]:
    st = pd.read_csv(stored_csv, usecols=lambda c: c in ["image_path"] + CONCEPTS, low_memory=False)
    st["key"] = st["image_path"].map(image_key)
    st = st.drop_duplicates("key").set_index("key")
    common = new.index.intersection(st.index)
    res = {"stored_file": str(stored_csv), "stored_rows": int(len(st)), "matched_images": int(len(common))}
    a, b = new.loc[common, CONCEPTS].to_numpy(float), st.loc[common, CONCEPTS].to_numpy(float)
    ok = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    a, b = a[ok], b[ok]
    lo = lambda v: np.log(np.clip(v, 1e-12, 1 - 1e-12) / (1 - np.clip(v, 1e-12, 1 - 1e-12)))  # noqa: E731
    res["per_concept"] = {
        c: {"max_abs_diff": float(np.abs(a[:, j] - b[:, j]).max()), "mean_abs_diff": float(np.abs(a[:, j] - b[:, j]).mean()),
            "pearson_logit": float(np.corrcoef(lo(a[:, j]), lo(b[:, j]))[0, 1]) if len(a) > 2 else None}
        for j, c in enumerate(CONCEPTS)}
    res["max_abs_diff"] = float(np.abs(a - b).max()) if len(a) else None
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--derm1m-root", required=True)
    ap.add_argument("--checkpoint", required=True, help="DermLIP open_clip_pytorch_model.bin")
    ap.add_argument("--hf-dir", required=True, help="local copy of neuml/pubmedbert-base-embeddings "
                    "(config.json and tokenizer files)")
    ap.add_argument("--terms", required=True, help="ConceptTerms.json of Derm1M (concept_annotation/term_lists)")
    ap.add_argument("--features", nargs="+", required=True, help="NAME=folder written by extract_dermlip_image_features.py")
    ap.add_argument("--stored", nargs="*", default=[], help="NAME=CSV with image_path and the 7 stored scores")
    ap.add_argument("--combine", nargs="*", default=[], help="NEW=NAME1,NAME2 joins feature folders")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    ckpt = Path(args.checkpoint)
    text, tokenizer, record = build_text_tower(Path(args.derm1m_root), ckpt, Path(args.hf_dir))
    record.update({"checkpoint": str(ckpt), "checkpoint_sha256": sha256_of(ckpt), "terms": str(args.terms),
                   "temperature": TEMPERATURE, "templates": TEMPLATES, "references": REFERENCES})
    print(json.dumps({k: record[k] for k in ("text_tensors_loaded", "text_tensors_in_model", "dropped_buffers")}),
          flush=True)
    text = text.to(device).eval()

    sets = prompt_sets(Path(args.terms), tokenizer)
    ref = embed(text, tokenizer, REFERENCES, device)  # one reference prompt per template
    targets = {}
    for name, concepts in sets.items():
        targets[name] = [embed(text, tokenizer, [tpl.format(t) for tpl in TEMPLATES for t in terms], device)
                         .reshape(len(TEMPLATES), len(terms), -1) for terms in concepts.values()]
    with open(out / "prompt_sets.json", "w", encoding="utf-8") as f:
        json.dump(sets, f, indent=1)

    stored = dict(s.split("=", 1) for s in args.stored)
    feats = dict(s.split("=", 1) for s in args.features)
    record["datasets"] = {}
    results: Dict[str, Dict[str, object]] = {}
    for name, folder in feats.items():
        folder = Path(folder)
        index = pd.read_csv(folder / "index.csv")
        keys = index["image_path"].map(image_key).to_numpy()
        info = {"folder": str(folder), "images": int(len(keys))}
        results[name] = {"keys": keys}
        for norm in NORMS:
            f = np.load(folder / f"features_{norm}.npy").astype(np.float32)
            img = f / np.linalg.norm(f, axis=1, keepdims=True)
            results[name][f"dermlip_embedding__{norm}"] = img.astype(np.float32)
            for set_name in sets:
                results[name][f"{set_name}__{norm}"] = scores(img, targets[set_name], ref, device).astype(np.float32)
            if name in stored:
                v1 = pd.DataFrame(results[name][f"concepts_v1__{norm}"], columns=CONCEPTS, index=keys)
                v1 = v1[~v1.index.duplicated()]
                info[f"stored_vs_v1__{norm}"] = compare(v1, Path(stored[name]))
                print(f"{name} {norm}: max |v1 - stored| = {info[f'stored_vs_v1__{norm}']['max_abs_diff']}", flush=True)
            v1, v2 = results[name][f"concepts_v1__{norm}"], results[name][f"concepts_v2__{norm}"]
            ok = np.isfinite(v1).all(axis=1)
            info[f"streaks_v1_vs_v2__{norm}"] = {
                "mean_abs_diff": float(np.abs(v1[ok, 4] - v2[ok, 4]).mean()),
                "spearman": float(pd.Series(v1[ok, 4]).corr(pd.Series(v2[ok, 4]), method="spearman"))}
            info[f"rows_without_features__{norm}"] = int((~ok).sum())
        record["datasets"][name] = info
    for spec in args.combine:
        new, parts = spec.split("=", 1)
        parts = parts.split(",")
        results[new] = {k: np.concatenate([results[p][k] for p in parts]) for k in results[parts[0]]}
        record["datasets"][new] = {"combined_from": parts, "images": int(len(results[new]["keys"]))}
    for name, res in results.items():
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        for k, X in res.items():
            if k != "keys":
                np.savez_compressed(d / f"{k}.npz", keys=res["keys"].astype(str), X=X)
    record.update({"seconds": round(time.time() - t0, 1), "python": sys.version.split()[0], "torch": torch.__version__})
    with open(out / "score_record.json", "w", encoding="utf-8") as f:
        json.dump(record, f, indent=1)
    print(f"done in {record['seconds']} s -> {out}", flush=True)


if __name__ == "__main__":
    main()
