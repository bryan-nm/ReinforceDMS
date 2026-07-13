# ReinforceDMS

**Bidirectional DPO fine-tuning of ProtGPT3 on ProteinGym deep-mutational-scan
(DMS) preference pairs**, on top of the existing `ProtGPT3-1.3B-dpo` checkpoint.

The idea: DMS assays give per-variant fitness scores. Within an assay we form
preference pairs (chosen = higher fitness), and DPO shifts the model to prefer
fitness-improving residues in context — while staying anchored (KL) to the
starting `-dpo` model. The twist that makes an autoregressive model competitive
at a fundamentally bidirectional task (a point mutation's effect depends on
context on *both* sides) is ProtGPT3's **directional tokens**: we score every
sequence both N→C (`"1"`) and C→N (`"2"`) and use the *combined* log-likelihood
`½(LL_N2C + LL_C2N)` as the DPO reward. Each direction sees a side the other
can't; combining them approximates a masked-marginal variant score without an
encoder.

## What trains

- **Default: LoRA** on the Mixtral attention projections (`q/k/v/o`); experts and
  router stay frozen. The DPO **reference is the same model with adapters
  disabled** (`src/model.adapters_disabled`) — no second 1.3B copy in memory,
  and because the base is frozen the reference reproduces the starting `-dpo`
  checkpoint exactly.
- **`--full-finetune`**: unfreezes the whole model and loads a separate frozen
  reference. Heavier; use only if LoRA underfits.

## Objective (`src/dpo.py`)

Per pair, four framings are scored in one forward (`chosen/rejected × N2C/C2N`):

```
m_N2C  = (π_chosen_N2C − π_rej_N2C) − (ref_chosen_N2C − ref_rej_N2C)
m_C2N  = (π_chosen_C2N − π_rej_C2N) − (ref_chosen_C2N − ref_rej_C2N)
margin = ½(m_N2C + m_C2N)
loss   = −logσ(β·margin)              # or IPO: (margin − 1/2β)²
         · w_pair                     # score weight |Δscore|/assay_std (clipped)
         + λ·relu(−m_N2C·m_C2N)       # cross-direction consistency / noise filter
```

- **Score weighting** (`--no-score-weighting` to disable) uses the *continuous*
  DMS signal instead of a hard binary preference — bigger fitness gaps push harder.
- **IPO** (`--loss ipo`) resists overfitting on the near-deterministic pairs that
  score-gap thresholding produces.
- **Consistency term** penalizes pairs whose two directions disagree on the
  preference sign — regularizer *and* a filter on noisy DMS/annotation labels.

## Data (`src/data.py`)

ProteinGym substitution CSVs (`mutant, mutated_sequence, DMS_score,
DMS_score_bin`), one per assay. `mutated_sequence` is the full variant, scored
directly — no wild-type reconstruction (the constant WT term cancels in a
within-assay Spearman).

- **Held-out split is at the protein level**, not the assay level: assays are
  grouped by a `GENE_ORG` key (first two filename fields) so no protein appears
  in both train and test. This is what makes the eval *genuinely* held-out.
- Single-substitution variants only by default (`--include-multi` to keep multis).
- Pairs are capped per assay (`--pairs-per-assay`) so a few huge viral assays
  don't dominate, and filtered by a minimum z-scored score gap
  (`--min-score-gap-z`).

## Evaluation (`src/evaluate.py`, `src/eval_cli.py`)

The ProteinGym headline metric: **mean Spearman(model score, DMS_score) over
held-out assays**. Reported three ways — bidirectional, N2C-only, C2N-only — plus
a **position-stratified** breakdown (N2C should sag near the N-terminus, C2N near
the C-terminus; the combined score should stay flat). The training log also
prints the **baseline** (frozen `-dpo`) Spearman before any steps, so you see
exactly what DPO bought:

```
[baseline] val spearman: bidir=0.41 n2c=0.38 c2n=0.37 (nterm n2c=0.29 / cterm c2n=0.28)
[eval e2]  val spearman: bidir=0.46 n2c=0.41 c2n=0.42 ...
```

## Layout

```
config.py            paths (env-overridable) + all hyperparameters as dataclasses
src/dist.py          Aurora XPU + oneCCL bootstrap (adapted from mini-embed-filip)
src/tokens.py        directional [BOS,dir,…,EOS] framing; C2N reverses residues
src/data.py          assay discovery, protein-level split, pair construction
src/model.py         load ProtGPT3, LoRA inject + adapter-disable reference trick
src/dpo.py           bidirectional log-prob + DPO/IPO loss + consistency + metrics
src/evaluate.py      held-out Spearman (bidir / per-direction / position-stratified)
src/train.py         distributed training loop, periodic eval, checkpoints, resume
src/eval_cli.py      score a checkpoint on a held-out split, with reference delta
scripts/train.pbs    Aurora PBS: 16 nodes × 12 tiles = 192 ranks
scripts/smoke_test.sh  tiny local CPU run
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # on Aurora: `module load frameworks` first
```

`config.py` hardcodes the dev-box model/data paths but everything is
**environment-overridable** so a synced config doesn't clobber the cluster:

```bash
export RDMS_MODEL_DIR=/path/to/ProtGPT3-1.3B-dpo
export RDMS_DATA_DIR=/path/to/DMS_ProteinGym_substitutions
export RDMS_OUT_DIR=/path/to/runs
```

## Run

**Aurora (16 nodes):** `qsub scripts/train.pbs` — trains 3 epochs, evals on the
val split each epoch, then scores the held-out **test** split with the reference
delta. Adjust node count with `#PBS -l select=N` (ranks = N × 12); 16 nodes is a
good default here — the per-rank compute (LoRA on a 1.3B decoder, four short
forwards per pair) is light, so more nodes mostly buys larger effective batch and
faster epochs. Scale down to 4–8 nodes if the queue is busy; the global batch
just shrinks.

**Local smoke test:** `bash scripts/smoke_test.sh cpu` (a handful of assays, a
few pairs — exercises the full data → DPO → eval path). Point `RDMS_MODEL_DIR` at
the 112M checkpoint to make it quick.

**Score a trained checkpoint on the test split:**
```bash
python -m src.eval_cli --ckpt runs/.../checkpoints/best.pt --split test --baseline
```

## Notes / choices

- **Building on `-dpo`, not base.** The reference is the shipped `-dpo`
  checkpoint, so this DPO stacks the fitness objective on top of their
  pLDDT/low-complexity alignment. Watch that generation health (perplexity,
  pLDDT) doesn't regress while Spearman climbs — the two objectives can pull
  apart. Switch to the base model by pointing `RDMS_MODEL_DIR` at it if they do.
- **Length cap 1022 residues** (+ BOS/dir/EOS = 1025 = the tokenizer's
  `model_max_length`); longer variants/assays are skipped and this is logged.
- **XPU:** SDPA attention (flash kernels are CUDA-only), standard Mixtral ops, no
  custom kernels — the reason ProtGPT3 was chosen over a Mamba decoder for XPU.
- **Distributed** uses manual gradient averaging (`src/dist.average_gradients`)
  over the LoRA params rather than DDP — robust to the MoE graph and the
  adapter-toggle reference forward.
