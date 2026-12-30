#!/usr/bin/env python3
"""Zero-dependency Python 3.9+ verification of Wanda AblateGPT.add_batch vs WrappedGPT.add_batch.

Compares exact double-precision scalar recurrence arithmetic of:
  - WrappedGPT.add_batch (locuslab/wanda@8e8fc87b4a2f9955baa7e76e64d5fce7fa8724a6,
    lib/layerwrapper.py:22-35), used by prune_wanda (lib/prune.py:143, lib/prune_opt.py:139).
  - AblateGPT.add_batch  (locuslab/wanda@8e8fc87b4a2f9955baa7e76e64d5fce7fa8724a6,
    lib/ablate.py:28-43), used by prune_ablate for ablate_wanda_seq and ablate_wanda_iter
    (lib/prune.py:359,370-386; lib/prune_opt.py:332,343-358; scripts/ablate_weight_update.sh:1-32).

Scope:
  - Offline pure-Python stdlib verification of the exact update equations.
  - Does NOT run PyTorch, GPU kernels, LLaMA-7B pruning, or WikiText perplexity evaluation.
"""

import math
import random
from typing import List, Sequence, Tuple


def wrapped_gpt_scaler_row(batches: Sequence[Sequence[List[float]]]) -> List[float]:
    """Exact recurrence of WrappedGPT.add_batch (lib/layerwrapper.py:31-35)."""
    d_in = len(batches[0][0])
    scaler_row = [0.0] * d_in
    nsamples = 0
    for inp in batches:
        tmp = len(inp)
        scaler_row = [v * (nsamples / (nsamples + tmp)) for v in scaler_row]
        nsamples += tmp
        for j in range(d_in):
            norm_sq = sum(row[j] ** 2 for row in inp)
            scaler_row[j] += norm_sq / nsamples
    return scaler_row


def ablate_gpt_scaler_row(batches: Sequence[Sequence[List[float]]]) -> List[float]:
    """Exact recurrence of AblateGPT.add_batch (lib/ablate.py:36-43).

    Lines 41 and 43 pre-scale inp by sqrt(2 / nsamples) for Hessian H and then
    divide norm(inp, p=2, dim=1)**2 by nsamples again, producing a double division.
    """
    d_in = len(batches[0][0])
    scaler_row = [0.0] * d_in
    nsamples = 0
    for inp in batches:
        tmp = len(inp)
        scaler_row = [v * (nsamples / (nsamples + tmp)) for v in scaler_row]
        nsamples += tmp
        scale = math.sqrt(2.0 / nsamples)
        scaled_inp = [[x * scale for x in row] for row in inp]
        for j in range(d_in):
            norm_sq = sum(row[j] ** 2 for row in scaled_inp)
            scaler_row[j] += norm_sq / nsamples
    return scaler_row


def closed_form_ablate(batches: Sequence[Sequence[List[float]]]) -> List[float]:
    """Closed form: (1/N) * sum_m (2 * tmp_m / cum_m) * ||X_{m, j}||_2^2."""
    d_in = len(batches[0][0])
    cum = 0
    acc = [0.0] * d_in
    for inp in batches:
        tmp = len(inp)
        cum += tmp
        weight = (2.0 * tmp) / cum
        for j in range(d_in):
            acc[j] += weight * sum(row[j] ** 2 for row in inp)
    return [v / cum for v in acc]


def wanda_scores_and_pruned_idx(weights: Sequence[float], scaler_row: Sequence[float]) -> Tuple[List[float], int]:
    """Single output row: score_j = |W_j| * sqrt(scaler_row_j); prune smallest score."""
    scores = [abs(w) * math.sqrt(s) for w, s in zip(weights, scaler_row)]
    pruned = min(range(len(scores)), key=lambda j: scores[j])
    return scores, pruned


def effective_sample_size(n: int) -> Tuple[float, float, float, float]:
    """Exact normalized sample weights for tmp=1, t=1..n in AblateGPT.add_batch."""
    raw_weights = [2.0 / (t * n) for t in range(1, n + 1)]
    total = sum(raw_weights)
    norm_w = [w / total for w in raw_weights]
    n_eff = 1.0 / sum(w * w for w in norm_w)
    return n_eff, norm_w[0], sum(norm_w[:10]), norm_w[0] / norm_w[-1]


def main() -> None:
    weights = [1.0, 1.0]

    # 1. Normal control: identical sample norms across calibration calls.
    ctrl_batches = [[[2.0, 1.0]], [[2.0, 1.0]]]
    ctrl_w = wrapped_gpt_scaler_row(ctrl_batches)
    ctrl_a = ablate_gpt_scaler_row(ctrl_batches)
    ctrl_sw, ctrl_pw = wanda_scores_and_pruned_idx(weights, ctrl_w)
    ctrl_sa, ctrl_pa = wanda_scores_and_pruned_idx(weights, ctrl_a)
    print("=== Control (identical sample norms, N=2, tmp=1) ===")
    print(f"WrappedGPT scaler_row={ctrl_w}, scores={[round(x, 6) for x in ctrl_sw]}, ratio={ctrl_sw[0]/ctrl_sw[1]:.6f}, prune_col={ctrl_pw}")
    print(f"AblateGPT  scaler_row={ctrl_a}, scores={[round(x, 6) for x in ctrl_sa]}, ratio={ctrl_sa[0]/ctrl_sa[1]:.6f}, prune_col={ctrl_pa}")
    assert ctrl_pw == ctrl_pa
    assert math.isclose(ctrl_sw[0] / ctrl_sw[1], ctrl_sa[0] / ctrl_sa[1], rel_tol=1e-12)

    # 2. Minimal counterexample: N=2, tmp=1, d_in=2, d_out=1, W=[1, 1], prune 1 of 2.
    ce_batches = [[[2.0, 1.0]], [[0.0, math.sqrt(5.0)]]]
    ce_w = wrapped_gpt_scaler_row(ce_batches)
    ce_a = ablate_gpt_scaler_row(ce_batches)
    ce_cf = closed_form_ablate(ce_batches)
    ce_err = max(abs(a - b) for a, b in zip(ce_a, ce_cf))
    assert math.isclose(ce_err, 0.0, abs_tol=1e-12)
    ce_sw, ce_pw = wanda_scores_and_pruned_idx(weights, ce_w)
    ce_sa, ce_pa = wanda_scores_and_pruned_idx(weights, ce_a)
    print("\n=== Minimal Counterexample (N=2, tmp=1, d_in=2, W=[1, 1]) ===")
    print("Sample 1: [2, 1] (sq=[4, 1]); Sample 2: [0, sqrt(5)] (sq=[0, 5])")
    print(f"WrappedGPT scaler_row={[round(x, 6) for x in ce_w]}, scores={[round(x, 6) for x in ce_sw]}, prune_col={ce_pw}")
    print(f"AblateGPT  scaler_row={[round(x, 6) for x in ce_a]}, scores={[round(x, 6) for x in ce_sa]}, prune_col={ce_pa}")
    print(f"Closed-form AblateGPT={[round(x, 6) for x in ce_cf]} (max_err={ce_err:.2e})")
    assert ce_pw == 0 and ce_pa == 1

    # 3. Sample-order sensitivity check on the same two samples.
    rev_batches = list(reversed(ce_batches))
    rev_w = wrapped_gpt_scaler_row(rev_batches)
    rev_a = ablate_gpt_scaler_row(rev_batches)
    _, rev_pw = wanda_scores_and_pruned_idx(weights, rev_w)
    _, rev_pa = wanda_scores_and_pruned_idx(weights, rev_a)
    print("\n=== Sample-Order Sensitivity (reversed order) ===")
    print(f"WrappedGPT reversed scaler_row={[round(x, 6) for x in rev_w]}, prune_col={rev_pw} (invariant: {rev_pw == ce_pw})")
    print(f"AblateGPT  reversed scaler_row={[round(x, 6) for x in rev_a]}, prune_col={rev_pa} (invariant: {rev_pa == ce_pa})")
    assert rev_pw == ce_pw == 0
    assert rev_pa == 0 and ce_pa == 1

    # 4. Exact weighting profile at active ablation config N=128, tmp=1.
    n = 128
    h_n = sum(1.0 / t for t in range(1, n + 1))
    n_eff, first1, first10, ratio_1_to_n = effective_sample_size(n)
    print(f"\n=== Weighting Profile at Active Config (N={n}, tmp=1) ===")
    print(f"H_128 = {h_n:.6f}")
    print(f"Effective sample size N_eff = {n_eff:.2f} / {n} ({100 * n_eff / n:.2f}%)")
    print(f"Sample t=1 weight share  = {100 * first1:.2f}% (uniform: {100 / n:.2f}%, {first1 * n:.2f}x)")
    print(f"Samples t=1..10 share    = {100 * first10:.2f}% (uniform: {100 * 10 / n:.2f}%)")
    print(f"Weight ratio w_1 / w_128 = {ratio_1_to_n:.1f}x")

    # 5. Synthetic N=128 recurrence vs closed-form check (unit check, not LLM data).
    rng = random.Random(0)
    rand_batches = [[[rng.gauss(0.0, 1.0) for _ in range(8)]] for _ in range(n)]
    r_w = wrapped_gpt_scaler_row(rand_batches)
    r_a = ablate_gpt_scaler_row(rand_batches)
    r_cf = closed_form_ablate(rand_batches)
    max_err = max(abs(a - b) for a, b in zip(r_a, r_cf))
    w_mat = [[rng.gauss(0.0, 1.0) for _ in range(8)] for _ in range(64)]
    flips = 0
    total = 64 * 8
    for row in w_mat:
        sw = [abs(w) * math.sqrt(s) for w, s in zip(row, r_w)]
        sa = [abs(w) * math.sqrt(s) for w, s in zip(row, r_a)]
        mw = set(sorted(range(8), key=lambda j: sw[j])[:4])
        ma = set(sorted(range(8), key=lambda j: sa[j])[:4])
        flips += len(mw ^ ma)
    print(f"\n=== Synthetic N=128 Recurrence Check (seed=0, d_in=8) ===")
    print(f"max|AblateGPT - closed_form| = {max_err:.2e}")
    print(f"Synthetic 64x8 row-wise 50% mask symmetric diff: {flips}/{total} entries ({100 * flips / total:.2f}%)")


if __name__ == "__main__":
    main()
