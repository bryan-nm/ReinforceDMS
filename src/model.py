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


def load_model(cfg: ModelCfg, device, *, as_reference: bool = False):
    """Load ProtGPT3. Returns (model, adapters). For a frozen reference
    (`as_reference=True`) or full fine-tune, `adapters` is an empty list."""
    from transformers import AutoModelForCausalLM

    dtype = _DTYPES[cfg.dtype]
    try:  # transformers >=5 renamed torch_dtype -> dtype
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model_dir, dtype=dtype, attn_implementation=cfg.attn_impl,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model_dir, torch_dtype=dtype, attn_implementation=cfg.attn_impl,
        )
    model.config.use_cache = False
    model.to(device)

    if as_reference or cfg.full_finetune:
        if as_reference:
            for p in model.parameters():
                p.requires_grad_(False)
            model.eval()
        adapters: List[LoRALinear] = []
    else:
        adapters = inject_lora(model, cfg)

    if cfg.grad_checkpoint and not as_reference:
        model.gradient_checkpointing_enable()
    return model, adapters
