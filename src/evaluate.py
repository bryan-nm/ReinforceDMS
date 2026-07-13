"""Held-out DMS evaluation: mean Spearman(model score, DMS_score) per assay.

This is the ProteinGym headline metric, computed on entirely held-out proteins.
For each variant the model score is the bidirectional log-likelihood
½[LL_N2C + LL_C2N]; we also report N2C-only and C2N-only Spearman (to show the
bidirectional gain) and a position-stratified breakdown (N2C should sag near the
N-terminus, C2N near the C-terminus — the combined score should be flat).

Distributed: assays are sharded round-robin across ranks; each rank scores its
assays and the per-assay rows are all-gathered to every rank for aggregation.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch

from config import TrainCfg
from src import dist
from src.data import Assay
from src.dpo import seq_logprob
from src.model import adapters_disabled
from src.tokens import encode, pad_stack


def _rankdata(a: np.ndarray) -> np.ndarray:
    """Average-tie ranks (scipy.stats.rankdata 'average' method), numpy-only."""
    a = np.asarray(a)
    sorter = np.argsort(a, kind="mergesort")
    inv = np.empty(len(a), dtype=np.intp)
    inv[sorter] = np.arange(len(a))
    a_sorted = a[sorter]
    obs = np.r_[True, a_sorted[1:] != a_sorted[:-1]]
    dense = obs.cumsum()[inv]
    count = np.r_[np.nonzero(obs)[0], len(a)]
    return 0.5 * (count[dense] + count[dense - 1] + 1)


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
    if len(x) < 3:
        return float("nan")
    rx, ry = _rankdata(x), _rankdata(y)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


@torch.no_grad()
def _score_variants(model, seqs: List[str], device, max_tokens_per_batch: int = 16384):
    """Return (n2c_ll, c2n_ll) arrays [N] for a list of variant sequences.
    Sequences are length-sorted and packed to a rough token budget per batch."""
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    n2c = np.zeros(len(seqs), np.float32)
    c2n = np.zeros(len(seqs), np.float32)
    i = 0
    while i < len(order):
        j, tok = i, 0
        while j < len(order):
            L = len(seqs[order[j]]) + 3
            if j > i and tok + L > max_tokens_per_batch:
                break
            tok += L
            j += 1
        idx = order[i:j]
        for direction, dst in (("n2c", n2c), ("c2n", c2n)):
            ids, mask = pad_stack([encode(seqs[k], direction) for k in idx], device=device)
            ll = seq_logprob(model, ids, mask).float().cpu().numpy()
            for pos, k in enumerate(idx):
                dst[k] = ll[pos]
        i = j
    return n2c, c2n


def _mut_positions(assay: Assay) -> np.ndarray:
    pos = np.full(len(assay.mutants), -1, dtype=np.int64)
    for i, m in enumerate(assay.mutants):
        if m and ":" not in m and m[1:-1].isdigit():
            pos[i] = int(m[1:-1])
    return pos


def _assay_row(model, adapters, assay: Assay, cfg: TrainCfg, device,
               ref: bool) -> dict:
    seqs, scores = assay.seqs, assay.scores
    if len(seqs) > cfg.eval_max_variants_per_assay:
        rng = np.random.RandomState(0)
        sel = rng.choice(len(seqs), cfg.eval_max_variants_per_assay, replace=False)
        seqs = [seqs[k] for k in sel]
        scores = scores[sel]
        positions = _mut_positions(assay)[sel]
    else:
        positions = _mut_positions(assay)

    ctx = adapters_disabled(adapters) if ref else _nullctx()
    with ctx:
        n2c, c2n = _score_variants(model, seqs, device)
    bidir = 0.5 * (n2c + c2n)

    # position-stratified bidir Spearman: N-terminal third vs C-terminal third
    row = {
        "assay": assay.name, "n": len(seqs),
        "rho_bidir": _spearman(bidir, scores),
        "rho_n2c": _spearman(n2c, scores),
        "rho_c2n": _spearman(c2n, scores),
    }
    if (positions > 0).any():
        L = assay.seq_len
        nterm = positions <= L / 3
        cterm = positions > 2 * L / 3
        row["rho_bidir_nterm"] = _spearman(bidir[nterm], scores[nterm])
        row["rho_bidir_cterm"] = _spearman(bidir[cterm], scores[cterm])
        row["rho_n2c_nterm"] = _spearman(n2c[nterm], scores[nterm])
        row["rho_c2n_cterm"] = _spearman(c2n[cterm], scores[cterm])
    return row


import contextlib


@contextlib.contextmanager
def _nullctx():
    yield


def evaluate(model, adapters, assays: List[Assay], cfg: TrainCfg, env,
             ref: bool = False) -> Dict[str, float]:
    """Score this rank's shard of assays, all-gather, aggregate on every rank."""
    model.eval()
    my_rows = []
    for k in range(env.rank, len(assays), env.world_size):
        my_rows.append(_assay_row(model, adapters, assays[k], cfg, env.device, ref))
    gathered: List[List[dict]] = dist.all_gather_object(my_rows)
    rows = [r for chunk in gathered for r in chunk]

    def _mean(key):
        vals = [r[key] for r in rows if key in r and not np.isnan(r[key])]
        return float(np.mean(vals)) if vals else float("nan")

    summary = {
        "n_assays": len(rows),
        "spearman_bidir": _mean("rho_bidir"),
        "spearman_n2c": _mean("rho_n2c"),
        "spearman_c2n": _mean("rho_c2n"),
        "spearman_bidir_nterm": _mean("rho_bidir_nterm"),
        "spearman_bidir_cterm": _mean("rho_bidir_cterm"),
        "spearman_n2c_nterm": _mean("rho_n2c_nterm"),
        "spearman_c2n_cterm": _mean("rho_c2n_cterm"),
        "_rows": rows,
    }
    return summary
