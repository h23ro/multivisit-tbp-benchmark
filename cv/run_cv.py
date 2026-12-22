#!/usr/bin/env python3
"""Cross-validated training runs of the neural models.

One run = one experiment x one fold (repeat r, fold k) x one seed. Every run saves the
inner-validation and test-fold probabilities, so analyze_cv.py can build seed ensembles,
out-of-fold predictions, paired bootstrap intervals and operating points without retraining.

Run-level options (one output folder per combination):
  --imbalance kmeans_aug   5,000 training negatives chosen by k-means + augmented positives
              random_aug   5,000 random training negatives + augmented positives
              all_weighted all training negatives, no augmentation, weighted loss (used for all results)
  --cut none               full visit sequences
        first_high_risk    positives cut at their first high-risk visit; each negative cut to a length
                           drawn from the positives' cut lengths (fixed per lesion)
        last_dermoscopy    visits after the lesion's last dermoscopy-linked visit dropped

No model is selected here: every run stores its inner-validation AUROC, and configurations are
chosen afterwards on those values only (never on the test folds).

Models: per-visit branches of width 256 (embeddings), 32 (concept scores and any input of 64 values or
fewer) and 64 (metadata), GRU/LSTM width 128, AdamW, BCE with pos_weight, Youden threshold on the inner
validation part, metadata median-imputed and standardized with training statistics. Further:
  - visit features are gathered on the GPU (no per-lesion Python objects);
  - early stopping uses the whole inner-validation part;
  - concept and prompt scores and PCA components are standardized with training statistics;
    embeddings stay raw;
  - the shuffle control uses one fixed permutation per lesion from a stable hash (zlib.crc32),
    the same in every fold and seed.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch.nn.utils.rnn import pack_padded_sequence

from cv_data import MAX_VISITS, CVData, cut_lengths, stable_seed
from cv_metrics import auprc, auroc, evaluate_at, thresholds_from_validation

# -----------------------------------------------------------------------------
# Experiments
# -----------------------------------------------------------------------------
# Feature groups: panderm (1024) and dermlip (512) embeddings, used raw; concepts (stored DermLIP
# concept scores), concepts_v2 (fixed "streaks" terms), prompts_random_<i>, prompts_nonderm_<i>
# (7 control prompt scores); pca<k>_<base> (PCA of an embedding, fitted on the fold's training
# visits); meta (39 fields), meta_loc (11 location fields), meta_part (28 participant fields).
P, C, M = "panderm", "concepts", "meta"
PC = [P, C]


def _x(kind: str, inputs, **kw):
    return dict(kind=kind, inputs=list(inputs), **kw)


EXPERIMENTS: Dict[str, Dict[str, object]] = {
    # the 27 protocol-v2 configurations (arch_gru_relu is the same model as longitudinal_no_metadata)
    "single_first_full": _x("single", [P, C, M], visit="first"),
    "single_last_full": _x("single", [P, C, M], visit="last"),
    "single_first_embeddings_only": _x("single", [P], visit="first"),
    "single_last_embeddings_only": _x("single", [P], visit="last"),
    "single_first_emb_concepts": _x("single", PC, visit="first"),
    "single_last_emb_concepts": _x("single", PC, visit="last"),
    "single_first_concepts": _x("single", [C], visit="first"),
    "single_last_concepts": _x("single", [C], visit="last"),
    "longitudinal_full": _x("gru", [P, C, M]),
    "longitudinal_pre_last_full": _x("gru", [P, C, M], pre_last=True),
    "longitudinal_pre_last_embeddings_only": _x("gru", [P], pre_last=True),
    "longitudinal_late_fusion_full": _x("late", [P, C, M]),
    "longitudinal_no_embeddings": _x("gru", [C, M]),
    "longitudinal_no_concepts": _x("gru", [P, M]),
    "longitudinal_no_metadata": _x("gru", PC),
    "longitudinal_embeddings_only": _x("gru", [P]),
    "longitudinal_concepts_only": _x("gru", [C]),
    "longitudinal_metadata_only": _x("gru", [M]),
    "mean_pool_emb_concepts": _x("pool", PC, pool="mean"),
    "max_pool_emb_concepts": _x("pool", PC, pool="max"),
    "gru_shuffle_order_emb_concepts": _x("gru", PC, order="shuffle"),
    "gru_reverse_order_emb_concepts": _x("gru", PC, order="reverse"),
    "gru_length_one_emb_concepts": _x("gru", PC, length_one=True),
    "arch_lstm_relu": _x("lstm", PC),
    "arch_gru_elu": _x("gru", PC, activation="elu"),
    "arch_gru_tanh": _x("gru", PC, activation="tanh"),
    "arch_gru_swiglu": _x("gru", PC, activation="swiglu"),
    # pooling baselines, metadata subsets and matched representations
    "max_pool_embeddings_only": _x("pool", [P], pool="max"),
    "max_pool_concepts_only": _x("pool", [C], pool="max"),
    "longitudinal_metadata_location": _x("gru", ["meta_loc"]),
    "longitudinal_metadata_participant": _x("gru", ["meta_part"]),
    "single_first_metadata": _x("single", [M], visit="first"),
    "longitudinal_dermlip_only": _x("gru", ["dermlip"]),
    "longitudinal_dermlip_concepts": _x("gru", ["dermlip", C]),
    "single_first_dermlip_only": _x("single", ["dermlip"], visit="first"),
    "longitudinal_pca7_panderm": _x("gru", ["pca7_panderm"]),
    "longitudinal_pca32_panderm": _x("gru", ["pca32_panderm"]),
    "longitudinal_pca7_dermlip": _x("gru", ["pca7_dermlip"]),
    "longitudinal_pca32_dermlip": _x("gru", ["pca32_dermlip"]),
    "longitudinal_concepts_v2_only": _x("gru", ["concepts_v2"]),
    # concept scores on the logit scale (the stored scores saturate near 1 for several concepts)
    "longitudinal_concepts_logit_only": _x("gru", ["concepts_logit"]),
    "max_pool_concepts_logit_only": _x("pool", ["concepts_logit"], pool="max"),
    "single_first_concepts_logit": _x("single", ["concepts_logit"], visit="first"),
    "longitudinal_emb_concepts_logit": _x("gru", [P, "concepts_logit"]),
}
for _i in range(5):
    EXPERIMENTS[f"longitudinal_prompts_random_{_i}"] = _x("gru", [f"prompts_random_{_i}"])
    EXPERIMENTS[f"longitudinal_prompts_nonderm_{_i}"] = _x("gru", [f"prompts_nonderm_{_i}"])
# pre-last (all visits but the last) for the embeddings + concepts models (GRU, and max pooling)
EXPERIMENTS["longitudinal_pre_last_emb_concepts"] = _x("gru", PC, pre_last=True)
EXPERIMENTS["max_pool_pre_last_emb_concepts"] = _x("pool", PC, pool="max", pre_last=True)
# concept-wise ablation of the concept GRU (one concept left out / one concept alone;
# the index follows cv_data.CONCEPT_COLS)
for _i in range(7):
    EXPERIMENTS[f"longitudinal_concepts_drop{_i}"] = _x("gru", [f"concepts_drop{_i}"])
    EXPERIMENTS[f"longitudinal_concept_single{_i}"] = _x("gru", [f"concepts_only{_i}"])
# DINOv2 ViT-S/14, a general-domain encoder that cannot have seen the UQ tiles
EXPERIMENTS["longitudinal_dinov2_only"] = _x("gru", ["dinov2"])
EXPERIMENTS["max_pool_dinov2_only"] = _x("pool", ["dinov2"], pool="max")
EXPERIMENTS["single_first_dinov2_only"] = _x("single", ["dinov2"], visit="first")

V2 = list(EXPERIMENTS)[:27]
SETS = {
    "main": V2 + ["max_pool_embeddings_only", "max_pool_concepts_only", "longitudinal_metadata_location",
                  "longitudinal_metadata_participant", "single_first_metadata"],
    "imbalance": ["longitudinal_no_metadata", "longitudinal_embeddings_only", "longitudinal_concepts_only",
                  "max_pool_emb_concepts", "single_first_emb_concepts", "longitudinal_full",
                  "longitudinal_metadata_only"],
    "cut": ["single_first_emb_concepts", "single_last_emb_concepts", "longitudinal_no_metadata",
            "longitudinal_embeddings_only", "longitudinal_concepts_only", "max_pool_emb_concepts",
            "gru_shuffle_order_emb_concepts", "longitudinal_full"],
    "matched": ["longitudinal_embeddings_only", "longitudinal_concepts_only", "longitudinal_dermlip_only",
                "longitudinal_dermlip_concepts", "single_first_dermlip_only", "longitudinal_pca7_panderm",
                "longitudinal_pca32_panderm", "longitudinal_pca7_dermlip", "longitudinal_pca32_dermlip",
                "longitudinal_concepts_v2_only", "longitudinal_concepts_logit_only", "max_pool_concepts_logit_only",
                "single_first_concepts_logit", "longitudinal_emb_concepts_logit"]
               + [f"longitudinal_prompts_random_{i}" for i in range(5)]
               + [f"longitudinal_prompts_nonderm_{i}" for i in range(5)],
    "extra": ["longitudinal_pre_last_emb_concepts", "max_pool_pre_last_emb_concepts"]
             + [f"longitudinal_concepts_drop{i}" for i in range(7)]
             + [f"longitudinal_concept_single{i}" for i in range(7)],
    "dinov2": ["longitudinal_dinov2_only", "max_pool_dinov2_only", "single_first_dinov2_only"],
    "smoke": ["single_first_emb_concepts", "max_pool_emb_concepts", "longitudinal_no_metadata",
              "gru_shuffle_order_emb_concepts", "longitudinal_late_fusion_full", "arch_lstm_relu",
              "arch_gru_swiglu", "longitudinal_pre_last_embeddings_only", "longitudinal_metadata_location"],
}
COMPLEXITY = {"single": 0, "pool": 1, "gru": 2, "late": 3, "lstm": 3}  # tie rule of the selection


@dataclass
class TrainConfig:
    epochs: int = 60
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 10
    dropout: float = 0.25
    emb_hidden: int = 256
    low_hidden: int = 32
    meta_hidden: int = 64
    rnn_hidden: int = 128
    n_centroids: int = 5000


# -----------------------------------------------------------------------------
# Models (per-visit branches, sequence or pooling block and head, for any set of input groups)
# -----------------------------------------------------------------------------

def _act(name: str) -> nn.Module:
    return {"elu": nn.ELU(), "tanh": nn.Tanh(), "swiglu": nn.SiLU()}.get(name, nn.ReLU())


class Branch(nn.Module):
    def __init__(self, d_in: int, d_out: int, dropout: float, activation: str):
        super().__init__()
        self.swiglu = activation == "swiglu"
        if self.swiglu:
            self.net = nn.Sequential(nn.Linear(d_in, d_out * 2), nn.SiLU())
        else:
            self.net = nn.Sequential(nn.Linear(d_in, d_out), _act(activation), nn.LayerNorm(d_out), nn.Dropout(dropout))
        self.norm = nn.LayerNorm(d_out)
        self.drop = nn.Dropout(dropout)
        self.d_out = d_out

    def forward(self, x):
        if self.swiglu:
            a, b = self.net(x).chunk(2, dim=-1)
            return self.drop(self.norm(a * b))
        return self.net(x)


def branch_width(name: str, dim: int, cfg: TrainConfig) -> int:
    if name.startswith("meta"):
        return cfg.meta_hidden
    return cfg.emb_hidden if dim > 64 else cfg.low_hidden  # every input of <= 64 values gets the concept width


class Net(nn.Module):
    """single / pool: branches -> MLP head; gru / lstm: branches per visit -> RNN -> head;
    late: GRU over the non-metadata branches, fused with the metadata branch of the visit-mean metadata."""

    def __init__(self, dims: Dict[str, int], kind: str, cfg: TrainConfig, activation: str = "relu"):
        super().__init__()
        self.kind = kind
        self.names = list(dims)
        self.branches = nn.ModuleDict({n: Branch(d, branch_width(n, d, cfg), cfg.dropout, activation)
                                       for n, d in dims.items()})
        if kind in ("single", "pool"):
            parts = sum(b.d_out for b in self.branches.values())
            hidden = max(64, min(256, parts // 2))
            self.head = nn.Sequential(nn.Linear(parts, hidden), nn.ReLU(), nn.Dropout(cfg.dropout), nn.Linear(hidden, 1))
        elif kind == "late":
            self.temporal = [n for n in self.names if not n.startswith("meta")]
            self.static = [n for n in self.names if n.startswith("meta")]
            parts = sum(self.branches[n].d_out for n in self.temporal)
            self.rnn = nn.GRU(parts, cfg.rnn_hidden, batch_first=True)
            fusion = cfg.rnn_hidden + sum(self.branches[n].d_out for n in self.static)
            hidden = max(64, min(256, fusion // 2))
            self.head = nn.Sequential(nn.LayerNorm(fusion), nn.Linear(fusion, hidden), nn.ReLU(),
                                      nn.Dropout(cfg.dropout), nn.Linear(hidden, 1))
        else:
            parts = sum(b.d_out for b in self.branches.values())
            self.rnn = (nn.LSTM if kind == "lstm" else nn.GRU)(parts, cfg.rnn_hidden, batch_first=True)
            self.head = nn.Sequential(nn.LayerNorm(cfg.rnn_hidden), nn.Dropout(cfg.dropout), nn.Linear(cfg.rnn_hidden, 1))

    def _last_state(self, h, lengths):
        packed = pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out = self.rnn(packed)[1]
        return (out[0] if self.kind == "lstm" else out)[-1]

    def forward(self, xs: Dict[str, torch.Tensor], lengths: torch.Tensor) -> torch.Tensor:
        if self.kind in ("single", "pool"):
            return self.head(torch.cat([self.branches[n](xs[n]) for n in self.names], dim=-1)).squeeze(-1)
        if self.kind == "late":
            h = self._last_state(torch.cat([self.branches[n](xs[n]) for n in self.temporal], dim=-1), lengths)
            st = [self.branches[n](xs[n]) for n in self.static]  # static inputs arrive already averaged
            return self.head(torch.cat([h] + st, dim=-1)).squeeze(-1)
        h = self._last_state(torch.cat([self.branches[n](xs[n]) for n in self.names], dim=-1), lengths)
        return self.head(h).squeeze(-1)


# -----------------------------------------------------------------------------
# Fold preparation
# -----------------------------------------------------------------------------

def standardize(X: np.ndarray, fit_rows: np.ndarray, impute: bool = False) -> np.ndarray:
    if impute:
        med = np.nanmedian(X[fit_rows], axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        X = np.where(np.isfinite(X), X, med)
    Xf = X[fit_rows]
    mu, sd = Xf.mean(axis=0), Xf.std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return ((X - mu) / sd).astype(np.float32)


def build_group(data: CVData, name: str, fit_rows: np.ndarray) -> np.ndarray:
    """Visit-level matrix (original + augmented visits) of one feature group, fitted on fit_rows only."""
    m = re.fullmatch(r"(.+)_(drop|only)(\d+)", name)
    if m:  # <group>_drop<i>: the group without column i; <group>_only<i>: column i alone
        X = build_group(data, m.group(1), fit_rows)
        i = int(m.group(3))
        return np.delete(X, i, axis=1) if m.group(2) == "drop" else X[:, [i]]
    if name in ("panderm", "dermlip", "dinov2"):  # embeddings stay raw
        X = data.groups[name]
        if not np.isfinite(X).all():
            raise ValueError(f"{name}: {int((~np.isfinite(X).all(axis=1)).sum())} visits without values")
        return X.astype(np.float32)
    if name.endswith("_logit"):  # scores in (0, 1) on the logit scale, then standardized
        X = data.groups[name[: -len("_logit")]].astype(np.float64)
        X = np.clip(X, 1e-12, 1 - 1e-12)
        return standardize(np.log(X / (1 - X)), fit_rows, impute=True)
    if name.startswith("pca"):
        k_txt, base = name[3:].split("_", 1)
        X = data.groups[base]
        pca = PCA(n_components=int(k_txt), random_state=0).fit(X[fit_rows])
        return standardize(pca.transform(X).astype(np.float32), fit_rows)
    if name == "meta":
        return standardize(data.groups["meta_all"], fit_rows, impute=True)
    if name in ("meta_loc", "meta_part"):
        cols = data.location_cols if name == "meta_loc" else data.participant_cols
        idx = [data.metadata_cols.index(c) for c in cols]
        return standardize(data.groups["meta_all"][:, idx], fit_rows, impute=True)
    if name not in data.groups:
        raise KeyError(f"Feature group {name!r} is not loaded (add it with --features {name}=file.npz)")
    return standardize(data.groups[name], fit_rows, impute=True)


def select_training_negatives(data: CVData, neg_idx: np.ndarray, mode: str, n_keep: int, fold_tag: str,
                              cache_file: Path) -> np.ndarray:
    """Training negatives kept by the imbalance mode (selection on full sequences, cached per fold)."""
    if mode == "all_weighted" or len(neg_idx) <= n_keep:
        return neg_idx
    lids = data.lesions["lesion_id"].to_numpy()
    if cache_file.exists():
        chosen = set(json.load(open(cache_file, encoding="utf-8")))
        sel = np.asarray([i for i in neg_idx if lids[i] in chosen])
        if len(sel) != len(chosen):
            raise RuntimeError(f"{cache_file} does not match this fold")
        return sel
    if mode == "random_aug":
        rng = np.random.RandomState(stable_seed(fold_tag, "random_negatives"))
        sel = np.sort(rng.choice(neg_idx, size=n_keep, replace=False))
    else:  # kmeans_aug, as data_prep/kmeans_negatives.py, on the training lesions of the fold
        seq, ln = data.seq[neg_idx], data.seq_len[neg_idx]
        emb, con = data.groups["panderm"], data.groups["concepts"]
        mean_emb = np.stack([emb[s[:l]].mean(axis=0) for s, l in zip(seq, ln)])
        mean_con = np.stack([con[s[:l]].mean(axis=0) for s, l in zip(seq, ln)])
        pcs = PCA(n_components=50, random_state=42).fit_transform(mean_emb).astype(np.float32)
        feats = np.concatenate([pcs, StandardScaler().fit_transform(mean_con).astype(np.float32)], axis=1)
        km = MiniBatchKMeans(n_clusters=n_keep, random_state=42, batch_size=min(10000, len(feats)),
                             max_iter=100, n_init=3)
        lab = km.fit_predict(feats)
        sel = []
        for c in range(n_keep):
            members = np.flatnonzero(lab == c)
            if len(members):
                d = ((feats[members] - km.cluster_centers_[c]) ** 2).sum(axis=1)
                sel.append(neg_idx[members[np.argmin(d)]])
        sel = np.sort(np.asarray(sel))
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(sorted(lids[sel].tolist()), f)
    return sel


class FoldData:
    """One fold on the device: visit features, and the train / val / test sequences."""

    def __init__(self, data: CVData, fold: Dict[str, object], groups: Sequence[str], imbalance: str, cut: str,
                 cfg: TrainConfig, device: torch.device, selection_dir: Path):
        les = data.lesions
        part = les["participant"].astype(str)
        self.idx = {s: np.flatnonzero(part.isin(set(fold[s])).to_numpy()) for s in ("train", "val", "test")}
        train_rows = data.seq[self.idx["train"]]
        fit_rows = np.unique(train_rows[train_rows >= 0])  # original visits of the training participants
        self.X = {g: torch.from_numpy(build_group(data, g, fit_rows)).to(device) for g in groups}
        self.lengths = cut_lengths(les, cut)
        assert (self.lengths <= data.seq_len).all() and (self.lengths >= 1).all()
        y = les["target"].to_numpy().astype(np.float32)
        tag = f"r{fold['repeat']}_f{fold['fold']}"
        tr = self.idx["train"]
        pos_tr, neg_tr = tr[y[tr] == 1], tr[y[tr] == 0]
        neg_kept = select_training_negatives(data, neg_tr, imbalance, cfg.n_centroids, tag,
                                             selection_dir / f"{imbalance}_{tag}.json")
        seqs, lens = [data.seq[pos_tr], data.seq[neg_kept]], [self.lengths[pos_tr], self.lengths[neg_kept]]
        ys = [np.ones(len(pos_tr), np.float32), np.zeros(len(neg_kept), np.float32)]
        ids = [pos_tr, neg_kept]
        n_aug = 0
        if imbalance in ("kmeans_aug", "random_aug"):
            lid_to_i = {l: i for i, l in enumerate(les["lesion_id"])}
            pos_ids = set(les["lesion_id"].iloc[pos_tr])
            take = np.flatnonzero([b in pos_ids for b in data.aug_base])
            if len(take):
                base_i = np.asarray([lid_to_i[b] for b in data.aug_base[take]])
                # augmented lesions have the base lesion's timepoints, so the base's cut length applies
                seqs.append(data.aug_seq[take])
                lens.append(np.minimum(data.aug_len[take], self.lengths[base_i]))
                ys.append(np.ones(len(take), np.float32))
                ids.append(-1 - take)  # augmented sequences: id -1-j for data.aug_ids[j]
                n_aug = len(take)
        self.train = dict(seq=np.concatenate(seqs), len=np.concatenate(lens), y=np.concatenate(ys),
                          ids=np.concatenate(ids))
        self.val = dict(seq=data.seq[self.idx["val"]], len=self.lengths[self.idx["val"]], y=y[self.idx["val"]],
                        ids=self.idx["val"])
        self.test = dict(seq=data.seq[self.idx["test"]], len=self.lengths[self.idx["test"]], y=y[self.idx["test"]],
                         ids=self.idx["test"])
        self.info = {
            "n_train_sequences": int(len(self.train["y"])), "n_train_positive_sequences": int(self.train["y"].sum()),
            "n_train_augmented": n_aug, "n_train_negatives_kept": int(len(neg_kept)),
            "n_train_negatives_available": int(len(neg_tr)), "n_val": int(len(self.val["y"])),
            "n_val_positive": int(self.val["y"].sum()), "n_test": int(len(self.test["y"])),
            "n_test_positive": int(self.test["y"].sum()),
        }
        self.device = device
        self.lesion_ids = les["lesion_id"].to_numpy()
        self.aug_ids = np.asarray(data.aug_ids)


def arrange(seq: np.ndarray, lens: np.ndarray, ids: np.ndarray, lesion_ids: np.ndarray, aug_ids: np.ndarray,
            order: str, pre_last: bool, length_one: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Visit-order controls; returns (sequences, lengths, keep-mask)."""
    seq, lens = seq.copy(), lens.copy()
    keep = np.ones(len(seq), dtype=bool)
    if order == "chronological" and not pre_last and not length_one:
        return seq, lens, keep
    for i in range(len(seq)):
        L = int(lens[i])
        s = seq[i, :L]
        if pre_last:
            if L < 2:
                keep[i] = False
                continue
            L -= 1
            s = s[:L]
        if length_one:
            s, L = s[L - 1:L], 1
        if order == "reverse":
            s = s[::-1]
        elif order == "shuffle":
            name = lesion_ids[ids[i]] if ids[i] >= 0 else aug_ids[-1 - ids[i]]
            s = s[np.random.RandomState(stable_seed(name, "visit_shuffle")).permutation(L)]
        row = np.full(MAX_VISITS, -1, dtype=np.int64)
        row[:L] = s
        seq[i], lens[i] = row, L
    return seq, lens, keep


def gather(fd: FoldData, names: Sequence[str], seq: torch.Tensor, lens: torch.Tensor, kind: str, exp: Dict):
    idx = seq.clamp(min=0)
    # A cut shortens lens but leaves the later visits in the row, so the mask must use lens as well:
    # with (seq >= 0) alone, max and mean pooling would still see the visits after the cut.
    steps = torch.arange(seq.shape[1], device=seq.device)
    mask = ((seq >= 0) & (steps.unsqueeze(0) < lens.unsqueeze(1))).unsqueeze(-1)
    xs = {}
    for n in names:
        x = fd.X[n][idx]  # [B, MAX_VISITS, d]
        if kind == "single":
            pos = torch.zeros_like(lens) if exp.get("visit") == "first" else lens - 1
            x = x[torch.arange(len(lens), device=x.device), pos]
        elif kind == "pool" or (kind == "late" and n.startswith("meta")):
            if exp.get("pool") == "max":
                x = x.masked_fill(~mask, float("-inf")).max(dim=1).values
            else:  # mean over the lesion's visits (late fusion averages its metadata the same way)
                x = (x * mask).sum(dim=1) / lens.unsqueeze(-1).clamp(min=1)
        else:
            x = x * mask
        xs[n] = x
    return xs


# -----------------------------------------------------------------------------
# Training and evaluation
# -----------------------------------------------------------------------------

def predict(model: Net, fd: FoldData, part: Dict, exp: Dict, bs: int = 2048) -> np.ndarray:
    model.eval()
    seq = torch.from_numpy(part["seq"]).to(fd.device)
    lens = torch.from_numpy(part["len"]).to(fd.device)
    out = []
    with torch.no_grad():
        for s in range(0, len(seq), bs):
            xs = gather(fd, model.names, seq[s:s + bs], lens[s:s + bs], str(exp["kind"]), exp)
            out.append(torch.sigmoid(model(xs, lens[s:s + bs])).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def train_run(fd: FoldData, exp: Dict, seed: int, cfg: TrainConfig) -> Tuple[Net, Dict, Dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    kind = str(exp["kind"])
    parts = {}
    for name, part in (("train", fd.train), ("val", fd.val), ("test", fd.test)):
        seq, lens, keep = arrange(part["seq"], part["len"], part["ids"], fd.lesion_ids, fd.aug_ids,
                                  str(exp.get("order", "chronological")), bool(exp.get("pre_last", False)),
                                  bool(exp.get("length_one", False)))
        parts[name] = {"seq": seq[keep], "len": lens[keep], "y": part["y"][keep], "ids": part["ids"][keep]}
    dims = {n: int(fd.X[n].shape[1]) for n in exp["inputs"]}
    model = Net(dims, kind, cfg, str(exp.get("activation", "relu"))).to(fd.device)
    ytr = parts["train"]["y"]
    pos_weight = torch.tensor([(len(ytr) - ytr.sum()) / max(ytr.sum(), 1)], device=fd.device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    seq_tr = torch.from_numpy(parts["train"]["seq"]).to(fd.device)
    len_tr = torch.from_numpy(parts["train"]["len"]).to(fd.device)
    y_tr = torch.from_numpy(ytr).to(fd.device)
    gen = torch.Generator().manual_seed(seed)
    best, best_epoch, best_state, wait, history = -np.inf, 0, copy.deepcopy(model.state_dict()), 0, []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(len(y_tr), generator=gen).to(fd.device)
        losses = []
        for s in range(0, len(perm), cfg.batch_size):
            b = perm[s:s + cfg.batch_size]
            loss = loss_fn(model(gather(fd, model.names, seq_tr[b], len_tr[b], kind, exp), len_tr[b]), y_tr[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        score = auroc(parts["val"]["y"], predict(model, fd, parts["val"], exp))
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_auroc": score})
        if np.isfinite(score) and score > best + 1e-5:
            best, best_epoch, best_state, wait = score, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    model.load_state_dict(best_state)
    n_params = int(sum(p.numel() for p in model.parameters()))
    return model, parts, {"history": history, "best_val_auroc": float(best), "best_epoch": best_epoch,
                          "n_params": n_params}


def run_one(fd: FoldData, fold: Dict, name: str, exp: Dict, seed: int, cfg: TrainConfig, out_dir: Path,
            save_model: bool) -> Dict:
    t0 = time.time()
    model, parts, info = train_run(fd, exp, seed, cfg)
    p_val = predict(model, fd, parts["val"], exp)
    p_test = predict(model, fd, parts["test"], exp)
    yv, yt = parts["val"]["y"], parts["test"]["y"]
    thr = thresholds_from_validation(yv, p_val)
    metrics = {
        "experiment": name, "repeat": fold["repeat"], "fold": fold["fold"], "seed": seed,
        "kind": exp["kind"], "complexity": COMPLEXITY[str(exp["kind"])], "inputs": exp["inputs"],
        "val_auroc": auroc(yv, p_val), "val_auprc": auprc(yv, p_val),
        "test_auroc": auroc(yt, p_test), "test_auprc": auprc(yt, p_test),
        "thresholds": thr, "test_at_threshold": {k: evaluate_at(yt, p_test, v) for k, v in thr.items()},
        "val_at_threshold": {k: evaluate_at(yv, p_val, v) for k, v in thr.items()},
        "n_val_used": int(len(yv)), "n_test_used": int(len(yt)), **fd.info,
        "best_epoch": info["best_epoch"], "epochs_run": len(info["history"]), "n_params": info["n_params"],
        "seconds": round(time.time() - t0, 1),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "predictions.npz", val_idx=parts["val"]["ids"], val_p=p_val.astype(np.float32),
                        test_idx=parts["test"]["ids"], test_p=p_test.astype(np.float32))
    pd.DataFrame(info["history"]).to_csv(out_dir / "history.csv", index=False)
    if save_model:
        torch.save(model.state_dict(), out_dir / "model.pt")
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:  # written last: marks the run as done
        json.dump(metrics, f, indent=1)
    return metrics


def parse_features(items: Sequence[str]) -> Dict[str, Path]:
    out = {}
    for it in items or []:
        name, path = it.split("=", 1)
        out[name] = Path(path)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--experiments", nargs="+", default=None)
    ap.add_argument("--set", choices=sorted(SETS), default=None)
    ap.add_argument("--imbalance", choices=["kmeans_aug", "random_aug", "all_weighted"], default="kmeans_aug")
    ap.add_argument("--cut", choices=["none", "first_high_risk", "last_dermoscopy"], default="none")
    ap.add_argument("--repeats", type=int, nargs="+", default=None)
    ap.add_argument("--fold-ids", type=int, nargs="+", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    ap.add_argument("--features", nargs="*", default=[], help="name=file.npz feature groups keyed by image")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--save-models", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    names = args.experiments or SETS[args.set or "main"]
    unknown = [n for n in names if n not in EXPERIMENTS]
    if unknown:
        raise SystemExit(f"Unknown experiments: {unknown}")
    if args.cut != "none":
        bad = [n for n in names if EXPERIMENTS[n].get("pre_last")]
        if bad:
            raise SystemExit(f"pre_last experiments are not defined with a cut: {bad}")
    cfg = TrainConfig(epochs=args.epochs, patience=args.patience, batch_size=args.batch_size)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data = CVData(Path(args.cache), parse_features(args.features))
    folds = json.load(open(args.folds, encoding="utf-8"))["folds"]
    if args.repeats is not None:
        folds = [f for f in folds if f["repeat"] in set(args.repeats)]
    if args.fold_ids is not None:
        folds = [f for f in folds if f["fold"] in set(args.fold_ids)]
    root = Path(args.out) / f"{args.imbalance}__{args.cut}"
    root.mkdir(parents=True, exist_ok=True)
    groups = sorted({g for n in names for g in EXPERIMENTS[n]["inputs"]})
    with open(root / f"run_config_{time.strftime('%Y%m%d_%H%M%S')}.json", "w", encoding="utf-8") as f:
        json.dump({"train_config": asdict(cfg), "imbalance": args.imbalance, "cut": args.cut,
                   "experiments": {n: EXPERIMENTS[n] for n in names}, "seeds": args.seeds, "groups": groups,
                   "cache": str(args.cache), "cache_report": {k: v for k, v in data.report.items() if k != "metadata_cols"},
                   "folds_file": str(args.folds), "folds": [(f["repeat"], f["fold"]) for f in folds],
                   "features": args.features, "torch": torch.__version__, "device": str(device)}, f, indent=1)
    print(f"{len(names)} experiments x {len(folds)} folds x {len(args.seeds)} seeds | {args.imbalance} | "
          f"cut={args.cut}", flush=True)
    for fold in folds:
        tag = f"r{fold['repeat']}_f{fold['fold']}"
        todo = [(n, s) for n in names for s in args.seeds if not (root / n / f"{tag}_s{s}" / "metrics.json").exists()]
        if not todo:
            continue
        t0 = time.time()
        needed = sorted({g for n, _ in todo for g in EXPERIMENTS[n]["inputs"]})
        fd = FoldData(data, fold, needed, args.imbalance, args.cut, cfg, device, Path(args.out) / "selection")
        print(f"fold {tag}: prepared in {time.time() - t0:.0f} s {fd.info}", flush=True)
        for n, s in todo:
            m = run_one(fd, fold, n, EXPERIMENTS[n], s, cfg, root / n / f"{tag}_s{s}", args.save_models)
            print(f"  {n:40s} s{s:<4d} val {m['val_auroc']:.3f} test {m['test_auroc']:.3f} "
                  f"(best epoch {m['best_epoch']}/{m['epochs_run']}, {m['seconds']:.0f} s)", flush=True)
        del fd
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
