"""Bidirectional DPO training of ProtGPT3 on ProteinGym DMS preference pairs.

Launch (Aurora, under mpiexec — see scripts/train.pbs):
    python -m src.train --device xpu --epochs 3 --batch-size 4

Local smoke test (tiny, CPU):
    python -m src.train --device cpu --epochs 1 --batch-size 2 \
        --pairs-per-assay 50 --max-assays 6 --eval-every-epochs 1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict

import numpy as np
import torch

from config import DataCfg, ModelCfg, TrainCfg
from src import dist
from src.data import (PairDataset, build_pairs, collate, discover_assays,
                      split_by_protein)
from src.dpo import dpo_step
from src.evaluate import evaluate
from src.model import (count_trainable, load_model, trainable_parameters)


def parse_args():
    d, m, t = DataCfg(), ModelCfg(), TrainCfg()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="auto")
    # data
    p.add_argument("--data-dir", default=d.data_dir)
    p.add_argument("--max-seq-len", type=int, default=d.max_seq_len)
    p.add_argument("--pairs-per-assay", type=int, default=d.pairs_per_assay)
    p.add_argument("--min-score-gap-z", type=float, default=d.min_score_gap_z)
    p.add_argument("--include-multi", action="store_true", help="keep multi-substitution variants")
    p.add_argument("--max-assays", type=int, default=0, help="0=all; >0 caps assays (smoke test)")
    # model
    p.add_argument("--model-dir", default=m.model_dir)
    p.add_argument("--full-finetune", action="store_true")
    p.add_argument("--lora-rank", type=int, default=m.lora_rank)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--attn-impl", default=m.attn_impl)
    # objective
    p.add_argument("--loss", choices=["dpo", "ipo"], default=t.loss)
    p.add_argument("--beta", type=float, default=t.beta)
    p.add_argument("--no-score-weighting", action="store_true")
    p.add_argument("--consistency-weight", type=float, default=t.consistency_weight)
    p.add_argument("--label-smoothing", type=float, default=t.label_smoothing)
    # optimization
    p.add_argument("--batch-size", type=int, default=t.batch_size)
    p.add_argument("--grad-accum", type=int, default=t.grad_accum)
    p.add_argument("--epochs", type=int, default=t.epochs)
    p.add_argument("--lr", type=float, default=t.lr)
    p.add_argument("--seed", type=int, default=t.seed)
    # logging / eval / ckpt
    p.add_argument("--log-every", type=int, default=t.log_every)
    p.add_argument("--eval-every-epochs", type=int, default=t.eval_every_epochs)
    p.add_argument("--eval-max-variants", type=int, default=t.eval_max_variants_per_assay)
    p.add_argument("--eval-on", choices=["val", "test"], default="val")
    p.add_argument("--ckpt-dir", default=t.ckpt_dir)
    p.add_argument("--resume", default=t.resume)
    return p.parse_args()


def build_cfgs(a):
    d = DataCfg(data_dir=a.data_dir, max_seq_len=a.max_seq_len,
                single_only=not a.include_multi, pairs_per_assay=a.pairs_per_assay,
                min_score_gap_z=a.min_score_gap_z)
    m = ModelCfg(model_dir=a.model_dir, full_finetune=a.full_finetune,
                 lora_rank=a.lora_rank, grad_checkpoint=a.grad_checkpoint,
                 attn_impl=a.attn_impl)
    t = TrainCfg(loss=a.loss, beta=a.beta, score_weighting=not a.no_score_weighting,
                 consistency_weight=a.consistency_weight, label_smoothing=a.label_smoothing,
                 batch_size=a.batch_size, grad_accum=a.grad_accum, epochs=a.epochs,
                 lr=a.lr, seed=a.seed, log_every=a.log_every,
                 eval_every_epochs=a.eval_every_epochs,
                 eval_max_variants_per_assay=a.eval_max_variants, ckpt_dir=a.ckpt_dir,
                 resume=a.resume)
    return d, m, t


def lr_lambda(step, total, warmup):
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    prog = (step - warmup) / max(total - warmup, 1)
    return 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))


def save_ckpt(path, model, mcfg, opt, sched, epoch, best, tcfg):
    if mcfg.full_finetune:
        weights = model.state_dict()
    else:
        weights = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    torch.save({"weights": weights, "full_finetune": mcfg.full_finetune,
                "opt": opt.state_dict(), "sched": sched.state_dict(),
                "epoch": epoch, "best": best, "cfg": asdict(tcfg)}, path)


def load_weights(model, ckpt):
    if ckpt.get("full_finetune"):
        model.load_state_dict(ckpt["weights"])
    else:
        own = dict(model.named_parameters())
        for n, w in ckpt["weights"].items():
            own[n].data.copy_(w.to(own[n].device))


def main():
    a = parse_args()
    dcfg, mcfg, tcfg = build_cfgs(a)
    env = dist.init_distributed(a.device)
    torch.manual_seed(tcfg.seed)
    np.random.seed(tcfg.seed)
    log = (lambda *m: print(*m, flush=True)) if env.is_main else (lambda *m: None)

    # ---- data ----
    assays = discover_assays(dcfg, limit=a.max_assays)
    train_assays, val_assays, test_assays = split_by_protein(assays, dcfg)
    eval_assays = val_assays if a.eval_on == "val" else test_assays
    pairs = build_pairs(train_assays, dcfg)
    ds = PairDataset(train_assays, pairs)
    log(f"[data] assays: {len(train_assays)} train / {len(val_assays)} val / "
        f"{len(test_assays)} test | pairs: {len(pairs)}")

    # ---- model ----
    model, adapters = load_model(mcfg, env.device)
    ref_model = None
    if mcfg.full_finetune:
        ref_model, _ = load_model(mcfg, env.device, as_reference=True)
    params = list(trainable_parameters(model))
    dist.broadcast_parameters(params)      # identical LoRA init across ranks
    log(f"[model] trainable params: {count_trainable(model):,} "
        f"({'full-FT' if mcfg.full_finetune else 'LoRA r=%d' % mcfg.lora_rank})")

    opt = torch.optim.AdamW(params, lr=tcfg.lr, weight_decay=tcfg.weight_decay,
                            betas=(0.9, 0.95))
    per_rank = (len(pairs) // max(env.world_size * tcfg.batch_size, 1)) * tcfg.batch_size
    steps_per_epoch = max(per_rank // tcfg.batch_size, 1)
    total_steps = steps_per_epoch * tcfg.epochs
    warmup = int(tcfg.warmup_frac * total_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, total_steps, warmup))

    start_epoch, best = 0, -1.0
    if tcfg.resume and os.path.exists(tcfg.resume):
        ck = torch.load(tcfg.resume, map_location=env.device)
        load_weights(model, ck)
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_epoch, best = ck["epoch"] + 1, ck.get("best", -1.0)
        log(f"[resume] from {tcfg.resume} at epoch {start_epoch}")

    os.makedirs(tcfg.ckpt_dir, exist_ok=True)

    # ---- baseline (starting -dpo) held-out Spearman ----
    if tcfg.eval_baseline and start_epoch == 0:
        base = evaluate(model, adapters, eval_assays, tcfg, env, ref=not mcfg.full_finetune)
        log(f"[baseline] {a.eval_on} spearman: bidir={base['spearman_bidir']:.4f} "
            f"n2c={base['spearman_n2c']:.4f} c2n={base['spearman_c2n']:.4f} "
            f"(nterm n2c={base['spearman_n2c_nterm']:.4f} / cterm c2n={base['spearman_c2n_cterm']:.4f})")
        if env.is_main:
            _write_metrics(tcfg.ckpt_dir, {"epoch": -1, "split": a.eval_on, **_strip(base)})

    # ---- train ----
    for epoch in range(start_epoch, tcfg.epochs):
        model.train()
        perm = np.random.RandomState(1000 + epoch).permutation(len(pairs))[:per_rank * env.world_size]
        my = perm[env.rank * per_rank:(env.rank + 1) * per_rank]
        opt.zero_grad(set_to_none=True)
        t0, run = time.time(), {}
        for step in range(steps_per_epoch):
            idxs = my[step * tcfg.batch_size:(step + 1) * tcfg.batch_size]
            batch = collate([ds.encoded(int(i)) for i in idxs], device=env.device)
            out = dpo_step(model, adapters, batch, tcfg, ref_model=ref_model)
            (out.loss / tcfg.grad_accum).backward()
            if (step + 1) % tcfg.grad_accum == 0 or step + 1 == steps_per_epoch:
                dist.average_gradients(params)
                torch.nn.utils.clip_grad_norm_(params, tcfg.grad_clip)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            for k, v in out.metrics.items():
                run[k] = run.get(k, 0.0) + v
            if env.is_main and (step + 1) % tcfg.log_every == 0:
                n = tcfg.log_every
                sps = (step + 1) / (time.time() - t0)
                log(f"[e{epoch} {step+1}/{steps_per_epoch}] lr={sched.get_last_lr()[0]:.2e} "
                    f"loss={run['loss']/n:.4f} acc={run['acc']/n:.3f} "
                    f"margin={run['margin']/n:+.3f} dir_agree={run['dir_agree']/n:.3f} "
                    f"({sps:.2f} it/s)")
                run = {}

        # ---- periodic held-out eval ----
        if (epoch + 1) % tcfg.eval_every_epochs == 0 or epoch + 1 == tcfg.epochs:
            res = evaluate(model, adapters, eval_assays, tcfg, env, ref=False)
            log(f"[eval e{epoch}] {a.eval_on} spearman: bidir={res['spearman_bidir']:.4f} "
                f"n2c={res['spearman_n2c']:.4f} c2n={res['spearman_c2n']:.4f} "
                f"(nterm bidir={res['spearman_bidir_nterm']:.4f} / cterm bidir={res['spearman_bidir_cterm']:.4f})")
            if env.is_main:
                _write_metrics(tcfg.ckpt_dir, {"epoch": epoch, "split": a.eval_on, **_strip(res)})
                save_ckpt(os.path.join(tcfg.ckpt_dir, f"epoch{epoch:02d}.pt"),
                          model, mcfg, opt, sched, epoch, best, tcfg)
                if res["spearman_bidir"] > best:
                    best = res["spearman_bidir"]
                    save_ckpt(os.path.join(tcfg.ckpt_dir, "best.pt"),
                              model, mcfg, opt, sched, epoch, best, tcfg)
                    log(f"[eval e{epoch}] new best bidir spearman = {best:.4f}")

    dist.cleanup()


def _strip(summary):
    return {k: v for k, v in summary.items() if k != "_rows"}


def _write_metrics(ckpt_dir, row):
    path = os.path.join(ckpt_dir, "eval_log.jsonl")
    with open(path, "a") as fh:
        fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
