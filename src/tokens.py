"""Sequence <-> token-id encoding for ProtGPT3, with directional framing.

Every scored sequence is framed as  [BOS, dir, r_1, ..., r_L, EOS]  where `dir`
is the N-to-C ("1"=4) or C-to-N ("2"=5) control token. For C-to-N we reverse
the residue order before tokenizing (the model was trained to read the reversed
sequence under token "2"). The char-level vocab makes reversal exact — a point
mutation stays a single token change in either direction.
"""
from __future__ import annotations

from typing import List, Tuple

import torch

from config import BOS_ID, EOS_ID, PAD_ID, UNK_ID, DIR_TOKEN, RES2ID


def encode(seq: str, direction: str) -> List[int]:
    """Encode an amino-acid string (given N->C) into token ids for `direction`.

    direction: "n2c" or "c2n". For "c2n" the residues are reversed first.
    """
    residues = seq if direction == "n2c" else seq[::-1]
    body = [RES2ID.get(c, UNK_ID) for c in residues]
    return [BOS_ID, DIR_TOKEN[direction]] + body + [EOS_ID]


def pad_stack(seqs: List[List[int]], device=None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Right-pad a list of token-id lists to a [N, Lmax] LongTensor + mask."""
    lmax = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), lmax), PAD_ID, dtype=torch.long)
    mask = torch.zeros((len(seqs), lmax), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, : len(s)] = 1
    if device is not None:
        ids, mask = ids.to(device), mask.to(device)
    return ids, mask
