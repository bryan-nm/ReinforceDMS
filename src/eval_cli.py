"""Score a trained checkpoint on a held-out split (default: test).

    python -m src.eval_cli --ckpt runs/checkpoints/best.pt --split test --device xpu

Reports mean Spearman (bidirectional / N2C / C2N, plus position-stratified) and
writes a per-assay TSV. With --baseline it also scores the frozen reference
(the starting ProtGPT3-*-dpo) so you see the delta DPO bought.
"""
from __future__ import annotations

import argparse
import csv
import os

import torch

from config import DataCfg, ModelCfg, TrainCfg
from src import dist
from src.data import discover_assays, split_by_protein
from src.evaluate import evaluate
from src.model import load_model
from src.train import load_weights


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", choices=["train", "val", "test"], default="test")
    p.add_argument("--device", default="auto")
    p.add_argument("--data-dir", default=DataCfg().data_dir)
    p.add_argument("--model-dir", default=ModelCfg().model_dir)
    p.add_argument("--baseline", action="store_true", help="also score the frozen reference")
    p.add_argument("--out", default="")
    args = p.parse_args()

    env = dist.init_distributed(args.device)
    if not os.path.exists(args.ckpt):
        if env.is_main:
            print(f"[eval] checkpoint not found: {args.ckpt}\n"
                  f"       (did training finish and write it? nothing to evaluate)",
                  flush=True)
        dist.cleanup()
        return
    dcfg = DataCfg(data_dir=args.data_dir)
    tcfg = TrainCfg()
    assays = discover_assays(dcfg)
    tr, va, te = split_by_protein(assays, dcfg)
    split = {"train": tr, "val": va, "test": te}[args.split]

    ck = torch.load(args.ckpt, map_location=env.device)
    mcfg = ModelCfg(model_dir=args.model_dir, full_finetune=ck.get("full_finetune", False))
    model, adapters = load_model(mcfg, env.device)
    load_weights(model, ck)

    res = evaluate(model, adapters, split, tcfg, env, ref=False)
    if env.is_main:
        print(f"[{args.split}] policy  bidir={res['spearman_bidir']:.4f} "
              f"n2c={res['spearman_n2c']:.4f} c2n={res['spearman_c2n']:.4f} "
              f"| nterm(n2c={res['spearman_n2c_nterm']:.4f} bidir={res['spearman_bidir_nterm']:.4f}) "
              f"cterm(c2n={res['spearman_c2n_cterm']:.4f} bidir={res['spearman_bidir_cterm']:.4f})",
              flush=True)

    if args.baseline and not mcfg.full_finetune:
        base = evaluate(model, adapters, split, tcfg, env, ref=True)
        if env.is_main:
            print(f"[{args.split}] ref     bidir={base['spearman_bidir']:.4f} "
                  f"n2c={base['spearman_n2c']:.4f} c2n={base['spearman_c2n']:.4f} "
                  f"| Δbidir={res['spearman_bidir']-base['spearman_bidir']:+.4f}", flush=True)

    if env.is_main:
        out = args.out or os.path.join(os.path.dirname(args.ckpt) or ".",
                                       f"eval_{args.split}_per_assay.tsv")
        rows = res["_rows"]
        keys = sorted({k for r in rows for k in r})
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys, delimiter="\t")
            w.writeheader()
            for r in sorted(rows, key=lambda r: r["assay"]):
                w.writerow(r)
        print(f"[eval] wrote {out}", flush=True)
    dist.cleanup()


if __name__ == "__main__":
    main()
