"""What did DPO learn? — the position-averaged substitution-effect matrix M,
and its relationship to codon (nucleotide-change) distance.

Reads the per-variant dump shards (src/dump_scores.py) and computes, per single
substitution a->b:
    delta_v   = dpo_bidir - base_bidir          (per variant; bidir = mean of dirs)
    delta_c   = delta_v - assay_mean(delta_v)   (per-assay centered: removes the
                                                 global/assay-level DPO shift, keeps
                                                 the substitution-type structure)
    M[a,b]    = mean_v delta_c                   (the learned correction, 20x20)

Then tests the hypothesis that DPO adds score to evolutionarily-inaccessible
substitutions: compare M grouped by codon distance D[a,b] in {1,2,3}, with an
OLS control for amino-acid composition (so the effect isn't just "which residues
are involved").

    python analysis/dpo_learning.py outputs/<jobid>/dump [--out fig.png]

No torch / scipy needed (numpy only; matplotlib optional for the figure).
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
import os
from collections import defaultdict

import numpy as np

AAS = "ACDEFGHIKLMNPQRSTVWY"
IDX = {a: i for i, a in enumerate(AAS)}

CODON_TABLE = {
 'TTT':'F','TTC':'F','TTA':'L','TTG':'L','CTT':'L','CTC':'L','CTA':'L','CTG':'L',
 'ATT':'I','ATC':'I','ATA':'I','ATG':'M','GTT':'V','GTC':'V','GTA':'V','GTG':'V',
 'TCT':'S','TCC':'S','TCA':'S','TCG':'S','CCT':'P','CCC':'P','CCA':'P','CCG':'P',
 'ACT':'T','ACC':'T','ACA':'T','ACG':'T','GCT':'A','GCC':'A','GCA':'A','GCG':'A',
 'TAT':'Y','TAC':'Y','CAT':'H','CAC':'H','CAA':'Q','CAG':'Q','AAT':'N','AAC':'N',
 'AAA':'K','AAG':'K','GAT':'D','GAC':'D','GAA':'E','GAG':'E','TGT':'C','TGC':'C',
 'TGG':'W','CGT':'R','CGC':'R','CGA':'R','CGG':'R','AGT':'S','AGC':'S','AGA':'R','AGG':'R',
 'GGT':'G','GGC':'G','GGA':'G','GGG':'G',
}


def codon_distance_matrix():
    codons = {aa: [c for c, a in CODON_TABLE.items() if a == aa] for aa in AAS}
    D = np.zeros((20, 20), int)
    for i, a in enumerate(AAS):
        for j, b in enumerate(AAS):
            if a == b:
                continue
            D[i, j] = min(sum(x != y for x, y in zip(ca, cb))
                          for ca in codons[a] for cb in codons[b])
    return D


def load_dump(dump_dir):
    rows = []
    files = sorted(glob.glob(os.path.join(dump_dir, "dump_rank*.csv")))
    if not files:
        raise SystemExit(f"no dump_rank*.csv in {dump_dir}")
    for f in files:
        with open(f) as fh:
            for r in csv.DictReader(fh):
                if r["wt"] not in IDX or r["mut"] not in IDX:
                    continue
                rows.append(r)
    assay = np.array([r["assay"] for r in rows])
    wt = np.array([IDX[r["wt"]] for r in rows])
    mut = np.array([IDX[r["mut"]] for r in rows])
    base = 0.5 * (np.array([float(r["base_n2c"]) for r in rows])
                  + np.array([float(r["base_c2n"]) for r in rows]))
    dpo = 0.5 * (np.array([float(r["dpo_n2c"]) for r in rows])
                 + np.array([float(r["dpo_c2n"]) for r in rows]))
    return assay, wt, mut, dpo - base, len(files)


def center_by_assay(assay, delta):
    out = delta.copy().astype(np.float64)
    for a in np.unique(assay):
        m = assay == a
        out[m] -= out[m].mean()
    return out


def spearman(x, y):
    def rank(a):
        s = np.argsort(np.argsort(a))
        return s.astype(float)
    rx, ry = rank(x), rank(y)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def perm_pvalue(stat_fn, x, y, obs, n=10000, seed=0):
    rng = np.random.RandomState(seed)
    cnt = 0
    for _ in range(n):
        cnt += abs(stat_fn(x, rng.permutation(y))) >= abs(obs)
    return (cnt + 1) / (n + 1)


def ols_distance_control(wt, mut, dist, delta):
    """OLS: delta ~ 1 + wt-dummies + mut-dummies + [is_d2, is_d3].
    Returns coefficients + analytic z for the two distance dummies — the DPO
    shift for 2-/3-nt substitutions relative to 1-nt, controlling for which
    amino acids are involved."""
    n = len(delta)
    cols = [np.ones(n)]
    names = ["intercept"]
    for a in range(1, 20):  # drop AA 0 to avoid collinearity with intercept
        cols.append((wt == a).astype(float)); names.append(f"wt_{AAS[a]}")
    for a in range(1, 20):
        cols.append((mut == a).astype(float)); names.append(f"mut_{AAS[a]}")
    cols.append((dist == 2).astype(float)); names.append("is_d2")
    cols.append((dist == 3).astype(float)); names.append("is_d3")
    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X, delta, rcond=None)
    resid = delta - X @ beta
    dof = n - X.shape[1]
    sigma2 = (resid @ resid) / dof
    XtX_inv = np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.diag(XtX_inv) * sigma2)
    out = {}
    for nm in ("is_d2", "is_d3"):
        k = names.index(nm)
        z = beta[k] / se[k]
        p = math.erfc(abs(z) / math.sqrt(2))  # two-sided normal approx
        out[nm] = (beta[k], se[k], z, p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump_dir")
    ap.add_argument("--min-count", type=int, default=30,
                    help="min variants for a substitution type to enter the M-by-type test")
    ap.add_argument("--out", default="dpo_learning.png")
    args = ap.parse_args()

    assay, wt, mut, delta_raw, nshard = load_dump(args.dump_dir)
    delta = center_by_assay(assay, delta_raw)
    D = codon_distance_matrix()
    print(f"[data] {len(delta):,} single-substitution variants from {nshard} shards, "
          f"{len(np.unique(assay))} assays")
    print(f"[data] global mean DPO shift (uncentered) = {delta_raw.mean():+.3f} "
          f"(removed by per-assay centering)")

    # M[a,b] and counts
    M = np.full((20, 20), np.nan)
    N = np.zeros((20, 20), int)
    sums = defaultdict(float); cnts = defaultdict(int)
    for a, b, d in zip(wt, mut, delta):
        sums[(a, b)] += d; cnts[(a, b)] += 1
    for (a, b), c in cnts.items():
        N[a, b] = c
        M[a, b] = sums[(a, b)] / c

    # ---- per-type test: one M per substitution type, grouped by codon distance ----
    types = [(a, b) for a in range(20) for b in range(20)
             if a != b and N[a, b] >= args.min_count]
    Mv = np.array([M[a, b] for a, b in types])
    Dv = np.array([D[a, b] for a, b in types])
    print(f"\n[per-type] {len(types)} substitution types with >= {args.min_count} variants")
    print("  codon distance |  n types |  mean M   median M")
    for d in (1, 2, 3):
        m = Dv == d
        if m.any():
            print(f"        {d}        |   {m.sum():4d}   | {Mv[m].mean():+.4f}   {np.median(Mv[m]):+.4f}")
    rho = spearman(Mv, Dv)
    p_rho = perm_pvalue(spearman, Mv, Dv, rho)
    print(f"  trend  Spearman(M, distance) = {rho:+.3f}   (perm p = {p_rho:.4f})")
    print(f"  --> hypothesis predicts POSITIVE trend (DPO adds score as distance grows)")

    # ---- per-variant OLS with AA-composition control ----
    ctrl = ols_distance_control(wt, mut, D[wt, mut], delta)
    print("\n[per-variant, controlling for wt & mut amino-acid identity]")
    for nm, (b, se, z, p) in ctrl.items():
        lab = "2-nt vs 1-nt" if nm == "is_d2" else "3-nt vs 1-nt"
        print(f"  {lab}:  Δ = {b:+.4f} ± {se:.4f}   z = {z:+.2f}   p = {p:.2e}")
    print("  --> positive & significant => DPO shift grows with codon distance even")
    print("      after removing which amino acids are involved (not a composition artifact)")

    _maybe_plot(M, N, D, Mv, Dv, args.out)


def _maybe_plot(M, N, D, Mv, Dv, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("\n[plot] matplotlib not available; skipping figure "
              "(numeric results above are the result).")
        return
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.2))
    lim = np.nanmax(np.abs(M))
    im = ax[0].imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax[0].set(title="M: learned DPO effect (wt→mut)", xlabel="mutant", ylabel="wild-type",
              xticks=range(20), yticks=range(20))
    ax[0].set_xticklabels(AAS, fontsize=7); ax[0].set_yticklabels(AAS, fontsize=7)
    fig.colorbar(im, ax=ax[0], fraction=0.046)
    im2 = ax[1].imshow(D, cmap="viridis")
    ax[1].set(title="codon distance (min nt changes)", xlabel="mutant", ylabel="wild-type",
              xticks=range(20), yticks=range(20))
    ax[1].set_xticklabels(AAS, fontsize=7); ax[1].set_yticklabels(AAS, fontsize=7)
    fig.colorbar(im2, ax=ax[1], fraction=0.046)
    groups = [Mv[Dv == d] for d in (1, 2, 3)]
    parts = ax[2].violinplot(groups, showmeans=True)
    ax[2].set(title="DPO effect vs codon distance", xlabel="min nucleotide changes",
              ylabel="M (per-assay-centered)", xticks=[1, 2, 3], xticklabels=["1", "2", "3"])
    ax[2].axhline(0, color="0.6", lw=0.8, ls="--")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    print(f"\n[plot] wrote {out}")


if __name__ == "__main__":
    main()
