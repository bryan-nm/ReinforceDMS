"""Isolate an XPU GPU page-fault: can ProtGPT3 do a forward+BACKWARD on one tile?

Runs OUTSIDE the training / data / distributed machinery — one process, one
tile, random inputs — to separate a model/IPEX *backward-kernel* problem from
memory, batching, or distributed (xccl) issues. The baseline eval already proves
the forward pass works on XPU, so this targets the one new thing in training:
the backward.

Run on a single tile (NOT under mpiexec):

    python scripts/xpu_smoke.py --device xpu --seq-len 64      # kernel test (tiny)
    python scripts/xpu_smoke.py --device xpu --seq-len 1000    # memory test (long)
    python scripts/xpu_smoke.py --device xpu --two-forward     # mimic dpo_step's policy+ref

Reading the result:
  * crashes at --seq-len 64  -> backward-kernel bug (MoE / IPEX), independent of
    size. Not a tuning problem; see notes at the bottom of this file.
  * works at 64, crashes at 1000 -> memory / sequence length. Fix with
    --grad-checkpoint, smaller --batch-size, lower --max-seq-len, length bucketing.
  * works here but training still crashes -> it's the 4x framing batch size,
    the average_gradients all-reduce, or a specific long batch. Re-test training
    single-rank with --batch-size 1 --max-seq-len 128 --log-every 1.
"""
from __future__ import annotations

import argparse
import os
import random
import sys

# Allow running as `python scripts/xpu_smoke.py` (scripts/ ends up on the path,
# not the repo root) by putting the repo root first.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from config import ModelCfg, BOS_ID, EOS_ID, DIR_TOKEN, RES2ID
from src import dist
from src.model import adapters_disabled, load_model, count_trainable


def rand_batch(n, L, device):
    res = list(RES2ID.values())
    rows = [[BOS_ID, DIR_TOKEN["n2c"]] + [random.choice(res) for _ in range(L)] + [EOS_ID]
            for _ in range(n)]
    ids = torch.tensor(rows, dtype=torch.long, device=device)
    return ids, torch.ones_like(ids)


def mem(device):
    if device.type == "xpu" and hasattr(torch.xpu, "memory_allocated"):
        return f"{torch.xpu.memory_allocated(device)/1e9:.1f}GB"
    return "n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--n-seqs", type=int, default=4)
    ap.add_argument("--full-finetune", action="store_true")
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--two-forward", action="store_true",
                    help="run a no_grad reference forward too (like dpo_step)")
    a = ap.parse_args()

    env = dist.init_distributed(a.device)   # single-rank when not under mpiexec
    device = env.device
    print(f"[xpu_smoke] device={device}", flush=True)

    mcfg = ModelCfg(full_finetune=a.full_finetune, grad_checkpoint=a.grad_checkpoint)
    model, adapters = load_model(mcfg, device)
    model.train()
    print(f"[xpu_smoke] loaded; trainable={count_trainable(model):,} mem={mem(device)}", flush=True)

    ids, mask = rand_batch(a.n_seqs, a.seq_len, device)
    print(f"[xpu_smoke] input {tuple(ids.shape)}", flush=True)

    print("[xpu_smoke] forward (grad)...", flush=True)
    logits = model(input_ids=ids, attention_mask=mask).logits
    loss = logits.float().log_softmax(-1).mean()
    print(f"[xpu_smoke]   forward ok, loss={loss.item():.4f} mem={mem(device)}", flush=True)

    if a.two_forward and adapters:
        print("[xpu_smoke] reference forward (no_grad, adapters disabled)...", flush=True)
        with torch.no_grad(), adapters_disabled(adapters):
            _ = model(input_ids=ids, attention_mask=mask).logits
        print("[xpu_smoke]   reference forward ok", flush=True)

    print("[xpu_smoke] backward...  <-- the suspected step", flush=True)
    loss.backward()
    if device.type == "xpu":
        torch.xpu.synchronize()
    g = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
    print(f"[xpu_smoke]   backward ok, grad_sum={g:.3e} mem={mem(device)}", flush=True)
    print("[xpu_smoke] PASS: forward+backward on one tile works.", flush=True)
    dist.cleanup()


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# If backward crashes even at --seq-len 64 (a pure kernel bug), things to try,
# roughly in order of effort:
#   1. Confirm it's the MoE: the crash flows through Mixtral's sparse MoE block
#      on the backward. A quick check is whether the *forward* alone (comment out
#      loss.backward) survives — the baseline eval says it does, so the fault is
#      in the backward of some op the forward uses (MoE scatter/gather is the
#      prime suspect on IPEX).
#   2. Try eager everywhere is already on. Try disabling any fused MLP path:
#      export IPEX flags if your stack exposes them, or load with a newer
#      intel-extension-for-pytorch if available in another `frameworks` module.
#   3. Gradient checkpointing (--grad-checkpoint) recomputes the forward during
#      backward; it does NOT avoid backprop-through-MoE, but it changes the
#      memory/kernel-dispatch pattern and sometimes dodges the faulting path.
#   4. As a last resort, replace MixtralSparseMoeBlock.forward with a simple
#      dense-loop-over-experts implementation (slower, but pure matmul/softmax
#      with no scatter) for training; the released weights are unchanged.
# ---------------------------------------------------------------------------
