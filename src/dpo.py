"""Bidirectional DPO objective.

Per pair we score four framings (chosen/rejected x N2C/C2N). The DPO reward uses
the *combined* bidirectional log-likelihood  LL(y) = ½[LL_N2C(y) + LL_C2N(y)],
so the mutated residue is scored against both its N- and C-terminal context — the
whole point of ProtGPT3's directional tokens. A cross-direction consistency term
penalizes pairs whose two directions disagree on the preference sign (also a
noise filter on the DMS labels).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from config import PROMPT_LEN, TrainCfg


def seq_logprob(model, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Sum log p(token_t | token_<t) over residue+EOS targets. Returns [N] fp32.

    The [BOS, dir] prefix (PROMPT_LEN tokens) is context, not scored: we drop the
    first (PROMPT_LEN-1) target positions and all padding.
    """
    logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1, :]
    targets = ids[:, 1:]
    logp = torch.log_softmax(logits.float(), dim=-1)
    tok = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)   # [N, L-1]
    score_mask = mask[:, 1:].bool().clone()
    score_mask[:, : PROMPT_LEN - 1] = False
    return (tok * score_mask).sum(-1)


def _split4(ll: torch.Tensor, B: int):
    """[4B] -> (c_n2c, c_c2n, r_n2c, r_c2n), each [B]."""
    return ll[:B], ll[B:2 * B], ll[2 * B:3 * B], ll[3 * B:]


@dataclass
class DPOOut:
    loss: torch.Tensor
    metrics: dict


def dpo_step(policy, adapters, batch, cfg: TrainCfg, ref_model=None) -> DPOOut:
    """One DPO forward. `ref_model` overrides the adapter-disable reference path
    (used in full-finetune mode). Returns loss + detached metrics."""
    from src.model import adapters_disabled

    ids, mask, B = batch["ids"], batch["mask"], batch["B"]

    # Reference forward FIRST (no_grad -> nothing retained), so its transient
    # activations don't coexist with the policy autograd graph. ref is a tiny
    # [4B] tensor; computing it before the policy forward cuts peak memory.
    with torch.no_grad():
        if ref_model is not None:
            ref = seq_logprob(ref_model, ids, mask)
        else:
            with adapters_disabled(adapters):
                ref = seq_logprob(policy, ids, mask)
    pol = seq_logprob(policy, ids, mask)                       # grad path

    pc_n, pc_c, pr_n, pr_c = _split4(pol, B)
    rc_n, rc_c, rr_n, rr_c = _split4(ref, B)

    # per-direction margins: (policy chosen-rejected) - (ref chosen-rejected)
    m_n = (pc_n - pr_n) - (rc_n - rr_n)
    m_c = (pc_c - pr_c) - (rc_c - rr_c)
    margin = 0.5 * (m_n + m_c)                                 # combined bidir margin

    if cfg.loss == "ipo":
        per = (margin - 1.0 / (2.0 * cfg.beta)) ** 2
    else:  # DPO (optionally cDPO label-smoothed)
        eps = cfg.label_smoothing
        per = -((1 - eps) * F.logsigmoid(cfg.beta * margin)
                + eps * F.logsigmoid(-cfg.beta * margin))

    if cfg.score_weighting:
        per = per * batch["weight"]

    loss = per.mean()
    if cfg.consistency_weight > 0:
        loss = loss + cfg.consistency_weight * F.relu(-m_n * m_c).mean()

    with torch.no_grad():
        chosen_rew = cfg.beta * (0.5 * (pc_n + pc_c) - 0.5 * (rc_n + rc_c))
        reject_rew = cfg.beta * (0.5 * (pr_n + pr_c) - 0.5 * (rr_n + rr_c))
        metrics = {
            "loss": loss.item(),
            "acc": (margin > 0).float().mean().item(),
            "margin": margin.mean().item(),
            "chosen_reward": chosen_rew.mean().item(),
            "reject_reward": reject_rew.mean().item(),
            "dir_agree": (torch.sign(m_n) == torch.sign(m_c)).float().mean().item(),
        }
    return DPOOut(loss=loss, metrics=metrics)
