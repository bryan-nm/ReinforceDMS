"""Dump per-variant scores for the "what did DPO learn?" analysis.

For every single-substitution variant in the requested split, scores it under
BOTH the trained policy (LoRA adapters on) and the frozen reference (adapters
off), in both reading directions, and writes per-rank CSV shards:

    assay, mutant, wt, pos, mut, dms_score, base_n2c, base_c2n, dpo_n2c, dpo_c2n

Each rank writes its own shard (dump_rank<NN>.csv) — no cross-rank gather — and
the local analysis (analysis/dpo_learning.py) globs them all. Run under mpiexec
exactly like eval:

    mpiexec -n <ranks> -ppn 12 python -m src.dump_scores \
        --ckpt outputs/<jobid>/checkpoints/best.pt --split all --device xpu \
        --out-dir outputs/<jobid>/dump
"""
from __future__ import annotations

import argparse
import csv
import os
from typing import List

import torch

from config import DataCfg, ModelCfg
from src import dist
from src.data import Assay, discover_assays, split_by_protein
from src.evaluate import _score_variants
from src.model import adapters_disabled, load_model
from src.train import load_weights


def _parse_single(mut: str):
    """'H24C' -> ('H', 24, 'C'); returns None for multi/malformed."""
    if not mut or ":" in mut or len(mut) < 3:
        return None
    wt, pos, sub = mut[0], mut[1:-1], mut[-1]
    if not pos.isdigit() or not wt.isalpha() or not sub.isalpha():
        return None
    return wt, int(pos), sub


def _score_split(model, adapters, assays: List[Assay], env, out_path: str,
                 max_per_assay: int):
    model.eval()
    rows = []
    for k in range(env.rank, len(assays), env.world_size):
        a = assays[k]
        # keep only single substitutions (the matrix is over single-residue types)
        keep = [(i, _parse_single(m)) for i, m in enumerate(a.mutants)]
        keep = [(i, p) for i, p in keep if p is not None]
        if max_per_assay and len(keep) > max_per_assay:
            step = len(keep) / max_per_assay
            keep = [keep[int(t * step)] for t in range(max_per_assay)]
        if not keep:
            continue
        idx = [i for i, _ in keep]
        seqs = [a.seqs[i] for i in idx]
        # trained (adapters on) then baseline (adapters off) — reference forward
        dpo_n2c, dpo_c2n = _score_variants(model, seqs, env.device)
        with adapters_disabled(adapters):
            base_n2c, base_c2n = _score_variants(model, seqs, env.device)
        for row_i, (i, (wt, pos, mut)) in enumerate(keep):
            rows.append((a.name, a.mutants[i], wt, pos, mut, float(a.scores[i]),
                         float(base_n2c[row_i]), float(base_c2n[row_i]),
                         float(dpo_n2c[row_i]), float(dpo_c2n[row_i])))
    with open(out_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["assay", "mutant", "wt", "pos", "mut", "dms_score",
                    "base_n2c", "base_c2n", "dpo_n2c", "dpo_c2n"])
        w.writerows(rows)
    return len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", choices=["train", "val", "test", "all"], default="all")
    p.add_argument("--device", default="auto")
    p.add_argument("--data-dir", default=DataCfg().data_dir)
    p.add_argument("--model-dir", default=ModelCfg().model_dir)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-per-assay", type=int, default=0, help="0 = all variants")
    args = p.parse_args()

    env = dist.init_distributed(args.device)
    dcfg = DataCfg(data_dir=args.data_dir)
    assays = discover_assays(dcfg)
    if args.split != "all":
        tr, va, te = split_by_protein(assays, dcfg)
        assays = {"train": tr, "val": va, "test": te}[args.split]

    ck = torch.load(args.ckpt, map_location=env.device)
    mcfg = ModelCfg(model_dir=args.model_dir, full_finetune=ck.get("full_finetune", False))
    model, adapters = load_model(mcfg, env.device)
    load_weights(model, ck)
    if not adapters and not mcfg.full_finetune:
        raise SystemExit("checkpoint has no LoRA adapters; baseline==policy, nothing to compare")

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"dump_rank{env.rank:04d}.csv")
    n = _score_split(model, adapters, assays, env, out_path, args.max_per_assay)
    print(f"[dump] rank {env.rank}: wrote {n} variants -> {out_path}", flush=True)
    dist.barrier()
    if env.is_main:
        print(f"[dump] done. Shards in {args.out_dir}/dump_rank*.csv", flush=True)
    dist.cleanup()


if __name__ == "__main__":
    main()
