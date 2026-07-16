"""ProteinGym DMS -> preference pairs for bidirectional DPO.

Pipeline:
  1. Discover assay CSVs (one per DMS experiment) in `data_dir`.
  2. Split at the PROTEIN level (assays grouped by a `GENE_ORG` key) so no
     protein straddles train/val/test — the held-out DMS sets are genuinely
     unseen proteins, not just unseen assays of a seen protein.
  3. Within each train assay, build preference pairs (chosen = higher DMS_score)
     with a minimum score gap, capped per assay so large assays don't dominate,
     each carrying a score weight w = |Δscore| / assay_std (clipped).

Each CSV has columns: mutant, mutated_sequence, DMS_score, DMS_score_bin.
`mutated_sequence` is the full variant sequence, ready to score — no wild-type
reconstruction needed (for within-assay Spearman the constant WT term cancels).
"""
from __future__ import annotations

import csv
import glob
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from config import DataCfg
from src.tokens import encode, pad_stack


def protein_key(assay_name: str) -> str:
    """Group assays by protein. ProteinGym files are named
    <UNIPROT>_<ORG>_<Author>_<Year>[...]; the first two fields identify the
    gene+organism, so multiple assays of the same protein share a key and land
    in the same split. Heuristic but prevents the obvious homolog leakage."""
    parts = assay_name.split("_")
    return "_".join(parts[:2]) if len(parts) >= 2 else assay_name


@dataclass
class Assay:
    name: str
    seqs: List[str]
    scores: np.ndarray            # float32 [N]
    mutants: List[str]            # e.g. "H24C" — used for position-stratified eval
    seq_len: int


def _read_assay(path: str, cfg: DataCfg) -> Optional[Assay]:
    seqs: List[str] = []
    scores: List[float] = []
    mutants: List[str] = []
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            mut = row.get("mutant", "")
            if cfg.single_only and ":" in mut:
                continue                       # skip multi-substitution variants
            seq = row["mutated_sequence"].strip()
            if not seq or len(seq) > cfg.max_seq_len:
                continue
            try:
                s = float(row["DMS_score"])
            except (KeyError, ValueError):
                continue
            seqs.append(seq)
            scores.append(s)
            mutants.append(mut)
    if len(seqs) < cfg.min_rows_per_assay:
        return None
    name = os.path.splitext(os.path.basename(path))[0]
    return Assay(name=name, seqs=seqs, scores=np.asarray(scores, np.float32),
                 mutants=mutants, seq_len=len(seqs[0]))


def discover_assays(cfg: DataCfg, limit: int = 0) -> List[Assay]:
    """Read assay CSVs. `limit>0` stops after that many usable assays (smoke
    tests / debugging) instead of parsing all 217 files."""
    paths = sorted(glob.glob(os.path.join(cfg.data_dir, "*.csv")))
    out = []
    for p in paths:
        a = _read_assay(p, cfg)
        if a is not None:
            out.append(a)
            if limit and len(out) >= limit:
                break
    return out


def split_by_protein(assays: List[Assay], cfg: DataCfg
                     ) -> Tuple[List[Assay], List[Assay], List[Assay]]:
    """Deterministic protein-level split into (train, val, test)."""
    keys = sorted({protein_key(a.name) for a in assays})
    rng = random.Random(cfg.split_seed)
    rng.shuffle(keys)
    n = len(keys)
    n_test = max(1, int(round(cfg.test_frac * n)))
    n_val = max(1, int(round(cfg.val_frac * n)))
    test_k = set(keys[:n_test])
    val_k = set(keys[n_test:n_test + n_val])
    train, val, test = [], [], []
    for a in assays:
        k = protein_key(a.name)
        (test if k in test_k else val if k in val_k else train).append(a)
    return train, val, test


# ---------------------------------------------------------------------------
# Preference pairs
# ---------------------------------------------------------------------------
@dataclass
class Pair:
    assay_idx: int    # index into the train-assay list
    i_chosen: int
    i_rejected: int
    weight: float


def build_pairs(train_assays: List[Assay], cfg: DataCfg) -> List[Pair]:
    """Sample capped, score-gap-filtered preference pairs within each assay."""
    rng = random.Random(cfg.pair_seed)
    pairs: List[Pair] = []
    for ai, a in enumerate(train_assays):
        std = float(a.scores.std()) + 1e-6
        n = len(a.seqs)
        made, attempts, cap_attempts = 0, 0, cfg.pairs_per_assay * 20
        while made < cfg.pairs_per_assay and attempts < cap_attempts:
            attempts += 1
            i, j = rng.randrange(n), rng.randrange(n)
            if i == j:
                continue
            gap = (a.scores[i] - a.scores[j]) / std
            if abs(gap) < cfg.min_score_gap_z:
                continue
            if gap > 0:
                ic, ir = i, j
            else:
                ic, ir = j, i
            w = min(abs(gap), cfg.weight_clip)
            pairs.append(Pair(assay_idx=ai, i_chosen=ic, i_rejected=ir, weight=w))
            made += 1
    rng.shuffle(pairs)
    return pairs


def pack_microbatches(indices: List[int], lengths: List[int], max_tokens: int
                     ) -> List[List[int]]:
    """Greedily pack length-sorted pairs into microbatches under a token budget.

    Each pair contributes 4 scored sequences (chosen/rejected x n2c/c2n), all
    padded to the batch's longest sequence, so a microbatch's cost is
    `count * 4 * padded_max_len`. `indices`/`lengths` must be sorted ascending by
    length (keeps padding waste low). A single pair that alone exceeds the budget
    still forms its own batch — never dropped. This bounds peak activation memory
    per step regardless of the sequence-length mix, which is what lets us train
    without gradient checkpointing.
    """
    batches: List[List[int]] = []
    cur: List[int] = []
    cur_max = 0
    for idx, L in zip(indices, lengths):
        padded = L + 3  # BOS, dir, EOS
        new_max = max(cur_max, padded)
        if cur and (len(cur) + 1) * 4 * new_max > max_tokens:
            batches.append(cur)
            cur, cur_max = [], 0
            new_max = padded
        cur.append(idx)
        cur_max = new_max
    if cur:
        batches.append(cur)
    return batches


def epoch_microbatches(pairs: List[Pair], assays: List[Assay], epoch: int,
                       rank: int, world: int, max_tokens: int) -> List[List[int]]:
    """Deterministically shard pairs for this rank/epoch and pack them into
    length-bucketed, token-budgeted microbatches (order shuffled so the model
    doesn't see all-short-then-all-long)."""
    perm = np.random.RandomState(1000 + epoch).permutation(len(pairs))
    n_use = (len(pairs) // max(world, 1)) * max(world, 1)
    perm = perm[:n_use]
    shard = perm[rank::world] if world > 1 else perm
    lengths = np.array([assays[pairs[i].assay_idx].seq_len for i in shard])
    order = np.argsort(lengths, kind="mergesort")
    s_idx = [int(shard[o]) for o in order]
    s_len = [int(lengths[o]) for o in order]
    batches = pack_microbatches(s_idx, s_len, max_tokens)
    random.Random(2000 + epoch * 100003 + rank).shuffle(batches)
    return batches


class PairDataset:
    """Holds the train assays + the flat pair list. Indexing returns encoded
    token-id lists for all four framings (chosen/rejected x n2c/c2n)."""

    def __init__(self, train_assays: List[Assay], pairs: List[Pair]):
        self.assays = train_assays
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def encoded(self, idx: int):
        p = self.pairs[idx]
        a = self.assays[p.assay_idx]
        cs, rs = a.seqs[p.i_chosen], a.seqs[p.i_rejected]
        return {
            "c_n2c": encode(cs, "n2c"), "c_c2n": encode(cs, "c2n"),
            "r_n2c": encode(rs, "n2c"), "r_c2n": encode(rs, "c2n"),
            "weight": p.weight,
        }


def collate(batch: List[dict], device=None) -> dict:
    """Stack a batch of `encoded(...)` dicts into one [4B, Lmax] tensor.

    Group order along dim 0: [c_n2c(B), c_c2n(B), r_n2c(B), r_c2n(B)] so the
    model runs a single forward and the caller splits the result into four [B]
    log-prob vectors. (Within a pair all four framings share a length, since
    substitutions preserve length; padding is only across pairs.)
    """
    B = len(batch)
    seqs = ([b["c_n2c"] for b in batch] + [b["c_c2n"] for b in batch]
            + [b["r_n2c"] for b in batch] + [b["r_c2n"] for b in batch])
    ids, mask = pad_stack(seqs, device=device)
    weight = torch.tensor([b["weight"] for b in batch], dtype=torch.float32,
                          device=device)
    return {"ids": ids, "mask": mask, "weight": weight, "B": B}
