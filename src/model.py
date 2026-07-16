"""Load ProtGPT3 (Mixtral) and attach LoRA adapters with a disable toggle.

The disable toggle is the memory trick that makes bidirectional DPO cheap: the
DPO *reference* is just the policy with all adapters switched off. Because the
base weights are frozen, `with adapters_disabled(model): ...` reproduces the
starting ProtGPT3-*-dpo checkpoint exactly — no second 1.3B copy needed.

`--full-finetune` skips LoRA (unfreezes the whole model); the caller then loads a
separate frozen reference model.
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import replace
from typing import Iterator, List

import torch
import torch.nn as nn

from config import ModelCfg

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


class LoRALinear(nn.Module):
    """Wrap a frozen nn.Linear with a low-rank residual. `enabled=False` makes it
    a pass-through to the frozen base (the reference path)."""

    def __init__(self, base: nn.Linear, rank: int, alpha: int, dropout: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scaling = alpha / rank
        self.enabled = True
        in_f, out_f = base.in_features, base.out_features
        dev, dt = base.weight.device, base.weight.dtype
        self.lora_a = nn.Parameter(torch.empty(rank, in_f, device=dev, dtype=dt))
        self.lora_b = nn.Parameter(torch.zeros(out_f, rank, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))  # B=0 => starts as no-op
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        delta = self.drop(x) @ self.lora_a.t() @ self.lora_b.t()
        return out + self.scaling * delta


def _iter_target_linears(model, targets: List[str]):
    for name, module in model.named_modules():
        for child_name, child in module.named_children():
            if isinstance(child, nn.Linear) and child_name in targets:
                yield module, child_name, child


def inject_lora(model, cfg: ModelCfg) -> List[LoRALinear]:
    for p in model.parameters():
        p.requires_grad_(False)
    adapters: List[LoRALinear] = []
    for parent, child_name, linear in list(_iter_target_linears(model, cfg.lora_targets)):
        lora = LoRALinear(linear, cfg.lora_rank, cfg.lora_alpha, cfg.lora_dropout)
        setattr(parent, child_name, lora)
        adapters.append(lora)
    return adapters


@contextlib.contextmanager
def adapters_disabled(adapters: List[LoRALinear]):
    """Temporarily switch every adapter off -> reference (base -dpo) forward."""
    prev = [a.enabled for a in adapters]
    for a in adapters:
        a.enabled = False
    try:
        yield
    finally:
        for a, e in zip(adapters, prev):
            a.enabled = e


def trainable_parameters(model) -> Iterator[nn.Parameter]:
    return (p for p in model.parameters() if p.requires_grad)


def count_trainable(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _resolve_attn_impl(attn_impl: str, device) -> str:
    """Force eager attention on XPU. ProtGPT3 is grouped-query (16 query heads,
    4 KV heads); IPEX's fused SDPA kernel can't broadcast the mismatched head
    counts and aborts the GPU with a 'NotPresent' page fault. Eager physically
    repeats the KV heads (`repeat_kv`) before attention, so no fused kernel is
    dispatched. Override by editing ModelCfg.attn_impl if a future IPEX fixes it."""
    dev_type = getattr(device, "type", str(device))
    if dev_type == "xpu" and attn_impl == "sdpa":
        print("[model] XPU detected: forcing attn_implementation='eager' "
              "(IPEX SDPA fused kernel mishandles grouped-query attention).",
              flush=True)
        return "eager"
    return attn_impl


def load_model(cfg: ModelCfg, device, *, as_reference: bool = False):
    """Load ProtGPT3. Returns (model, adapters). For a frozen reference
    (`as_reference=True`) or full fine-tune, `adapters` is an empty list."""
    from transformers import AutoModelForCausalLM

    dtype = _DTYPES[cfg.dtype]
    attn_impl = _resolve_attn_impl(cfg.attn_impl, device)
    try:  # transformers >=5 renamed torch_dtype -> dtype
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model_dir, dtype=dtype, attn_implementation=attn_impl,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model_dir, torch_dtype=dtype, attn_implementation=attn_impl,
        )
    model.config.use_cache = False
    model.to(device)

    if cfg.grad_checkpoint and not as_reference and getattr(device, "type", "") == "xpu":
        print("[model] WARNING: gradient checkpointing on XPU is unreliable with "
              "Mixtral MoE — routing non-determinism makes the recompute mismatch "
              "(CheckpointError). Prefer token-budget microbatching (default).",
              flush=True)

    if cfg.grad_checkpoint and not as_reference and cfg.lora_dropout > 0:
        # Dropout randomness isn't reproduced on the XPU checkpoint recompute,
        # which flips MoE top-2 routing and raises CheckpointError. Force it off.
        print(f"[model] grad checkpointing on: coercing lora_dropout "
              f"{cfg.lora_dropout} -> 0.0 (non-reproducible on recompute).", flush=True)
        cfg = replace(cfg, lora_dropout=0.0)

    if as_reference or cfg.full_finetune:
        if as_reference:
            for p in model.parameters():
                p.requires_grad_(False)
            model.eval()
        adapters: List[LoRALinear] = []
    else:
        adapters = inject_lora(model, cfg)

    if cfg.grad_checkpoint and not as_reference:
        # use_reentrant=False both saves memory and keeps the graph connected
        # through a frozen base (LoRA); enable_input_require_grads() is the belt
        # -and-braces version for older transformers where reentrant is default
        # (frozen embeddings would otherwise yield None grads under checkpoint).
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    return model, adapters
