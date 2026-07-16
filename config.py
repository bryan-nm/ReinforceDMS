"""Central configuration for ReinforceDMS.

Bidirectional DPO fine-tuning of ProtGPT3 on ProteinGym deep-mutational-scan
(DMS) preference pairs. Paths default to the dev-box layout but are
**environment-overridable** so a `config.py` synced to Aurora doesn't clobber the
cluster paths. Set these in the PBS script:

    export RDMS_MODEL_DIR=/flare/.../ProtGPT3-1.3B-dpo
    export RDMS_DATA_DIR=/flare/.../DMS_ProteinGym_substitutions
    export RDMS_OUT_DIR=/flare/.../reinforcedms-runs

Everything else is a plain dataclass — edit the defaults here or override on the
CLI (see `src/train.py --help`).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List

# ---------------------------------------------------------------------------
# Paths (env-overridable)
# ---------------------------------------------------------------------------
MODEL_DIR = os.environ.get(
    "RDMS_MODEL_DIR", "/flare/NLDesignProtein/bryan/RL-dev-space/models/ProtGPT3-1.3B-dpo"
)
DATA_DIR = os.environ.get(
    "RDMS_DATA_DIR", "/flare/NLDesignProtein/bryan/RL-dev-space/datasets/DMS_ProteinGym_substitutions"

)
OUT_DIR = os.environ.get(
    "RDMS_OUT_DIR", os.path.join(os.path.dirname(__file__), "runs")
)


# ---------------------------------------------------------------------------
# Tokenizer constants — fixed by the ProtGPT3 tokenizer (vocab_size 31).
# Verified against ProtGPT3-1.3B-dpo/tokenizer.json. Directional tokens:
#   "1" (id 4) = N-to-C, "2" (id 5) = C-to-N, placed right after BOS.
# ---------------------------------------------------------------------------
BOS_ID, EOS_ID, PAD_ID, UNK_ID = 1, 2, 0, 3
DIR_TOKEN = {"n2c": 4, "c2n": 5}
PROMPT_LEN = 2  # [BOS, dir] — never scored as targets

# residue char -> token id (from tokenizer.json; note J is absent from the vocab)
RES2ID = {
    "A": 6, "B": 7, "C": 8, "D": 9, "E": 10, "F": 11, "G": 12, "H": 13,
    "I": 14, "K": 15, "L": 16, "M": 17, "N": 18, "O": 19, "P": 20, "Q": 21,
    "R": 22, "S": 23, "T": 24, "U": 25, "V": 26, "W": 27, "X": 28, "Y": 29,
    "Z": 30,
}


@dataclass
class DataCfg:
    data_dir: str = DATA_DIR
    max_seq_len: int = 1022          # + [BOS,dir,EOS] = 1025 == model_max_length
    single_only: bool = True         # keep only single-substitution variants
    min_rows_per_assay: int = 32     # skip tiny assays (unstable pairs + Spearman)
    # protein-level split fractions (split by GENE_ORG key, not by assay)
    val_frac: float = 0.10
    test_frac: float = 0.10
    split_seed: int = 0
    # pair construction
    pairs_per_assay: int = 4000      # cap so big assays (e.g. ZIKV) don't dominate
    min_score_gap_z: float = 0.5     # reject pairs whose |Δscore|/assay_std < this
    weight_clip: float = 4.0         # clip per-pair score weight (z units)
    pair_seed: int = 0


@dataclass
class ModelCfg:
    model_dir: str = MODEL_DIR
    dtype: str = "bfloat16"
    attn_impl: str = "sdpa"          # flash kernels are CUDA-only; SDPA runs on XPU
    grad_checkpoint: bool = False
    full_finetune: bool = False      # False => LoRA (+ ref via adapter-disable)
    # LoRA
    lora_rank: int = 16
    lora_alpha: int = 32
    # 0.0: LoRA dropout is the only stochastic op inside a checkpointed decoder
    # layer, and its RNG isn't reproduced on the XPU recompute -> Mixtral MoE
    # routing counts differ -> CheckpointError. Keep at 0 while grad-checkpointing.
    lora_dropout: float = 0.0
    lora_targets: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )


@dataclass
class TrainCfg:
    # objective
    loss: str = "dpo"                # "dpo" | "ipo"
    beta: float = 0.1
    score_weighting: bool = True     # weight each pair by |Δscore| (z, clipped)
    consistency_weight: float = 0.05  # penalize N2C/C2N margin sign disagreement
    label_smoothing: float = 0.0     # cDPO-style; 0 disables
    # optimization
    # Token-budget microbatching bounds peak memory instead of a fixed pair
    # count (gradient checkpointing is unusable on XPU — MoE routing
    # non-determinism breaks the recompute check). Cap = pairs * 4 framings *
    # padded_max_len per step. ~8192 keeps a full-length batch near ~30 GB/tile;
    # raise for throughput if memory allows, lower if you still OOM.
    max_tokens_per_microbatch: int = 8192
    grad_accum: int = 1
    epochs: int = 3
    lr: float = 1e-4
    weight_decay: float = 0.0
    warmup_frac: float = 0.03
    grad_clip: float = 1.0
    seed: int = 0
    # logging / eval / ckpt
    log_every: int = 20
    eval_every_epochs: int = 1
    eval_max_variants_per_assay: int = 2000  # subsample huge assays during eval
    eval_baseline: bool = True       # also score the frozen ref (starting -dpo)
    ckpt_dir: str = os.path.join(OUT_DIR, "checkpoints")
    resume: str = ""                 # path to a checkpoint to resume from
