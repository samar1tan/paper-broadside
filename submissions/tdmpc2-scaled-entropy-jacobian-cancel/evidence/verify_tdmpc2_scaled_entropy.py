#!/usr/bin/env python3
"""Verify TD-MPC2 policy prior `scaled_entropy` Jacobian cancellation and pole.

Paper: TD-MPC2: Scalable, Robust World Models for Continuous Control
  arXiv:2310.16828v2 (submitted 2023-10-25, revised 2024-03-21, ICLR 2024)
  Accessed: 2026-12-30
  Section 3.1 Eq. (4) (policy objective), Section 3.3 (Action masking),
  Appendix "Policy prior" / Table 6 (entropy_coef = 1e-4, log_std in [-10, 2]).

Code: https://github.com/nicklashansen/tdmpc2
  Commit: 332f19e4aba4bffe2dc736f45ea7f7bdc585903a (pushed 2026-10-20)
  Files:
    - tdmpc2/common/world_model.py:160-186 (WorldModel.pi)
    - tdmpc2/common/math.py:16-29 (gaussian_logprob, squash)
    - tdmpc2/tdmpc2.py:219-227 (TDMPC2.update_pi)
    - tdmpc2/config.yaml:45-47 (log_std_min=-10, log_std_max=2, entropy_coef=1e-4)

Zero-dependency Python 3.9+ reproduction (stdlib only, fully offline).
Note: This reproduces the exact scalar formulas in WorldModel.pi and
TDMPC2.update_pi without running full TD-MPC2 RL training (torchrl/MuJoCo
not executed).
License: MITNC-1.0 (No Claude)
"""

import math
import random
from typing import List, Optional, Tuple

HALF_LOG_2PI = 0.9189385175704956  # exact literal from tdmpc2/common/math.py:19
EPS_DENOM = 1e-8                   # exact literal from world_model.py:178
EPS_SQUASH = 1e-6                  # exact literal from math.py:27


def tdmpc2_pi_entropy_terms(
    mu: List[float],
    log_std: List[float],
    eps: List[float],
    action_dims: Optional[float] = None,
) -> Tuple[float, float, float, float, float]:
    """Exact scalar mirror of WorldModel.pi (lines 168-185) + math.py (16-29).

    Returns:
        (lp_before, lp_after, code_scaled_entropy, true_entropy, dim_scaled_true_entropy)
    """
    d = len(mu)
    assert len(log_std) == d and len(eps) == d
    size = float(d) if action_dims is None else float(action_dims)

    # math.gaussian_logprob(eps, log_std)
    lp_before = sum(-0.5 * e * e - ls - HALF_LOG_2PI for e, ls in zip(eps, log_std))
    scaled_log_prob = lp_before * size

    # Reparameterization + math.squash(mean, action, log_prob)
    jac = 0.0
    for m, ls, e in zip(mu, log_std, eps):
        u = m + e * math.exp(ls)
        a = math.tanh(u)
        one_minus = max(0.0, 1.0 - a * a)
        jac += math.log(one_minus + EPS_SQUASH)
    lp_after = lp_before - jac

    # world_model.py:178, 183-184
    entropy_scale = scaled_log_prob / (lp_after + EPS_DENOM)
    code_scaled_entropy = -lp_after * entropy_scale
    true_entropy = -lp_after
    dim_scaled_true_entropy = size * true_entropy
    return lp_before, lp_after, code_scaled_entropy, true_entropy, dim_scaled_true_entropy


def analytic_grads_mu0_ls0(
    mu: List[float],
    log_std: List[float],
    eps: List[float],
    action_dims: Optional[float] = None,
) -> Tuple[float, float, float, float]:
    """Analytic d/d(mu[0]) and d/d(log_std[0]) for code_scaled_entropy and true_entropy."""
    d = len(mu)
    size = float(d) if action_dims is None else float(action_dims)
    lp0, lp1, _, _, _ = tdmpc2_pi_entropy_terms(mu, log_std, eps, action_dims)

    u0 = mu[0] + eps[0] * math.exp(log_std[0])
    a0 = math.tanh(u0)
    om0 = 1.0 - a0 * a0
    djac_du0 = (-2.0 * a0 * om0) / (om0 + EPS_SQUASH) if om0 > 0.0 else 0.0
    dlp1_dmu0 = -djac_du0
    dlp1_dls0 = -1.0 - djac_du0 * eps[0] * math.exp(log_std[0])
    dlp0_dls0 = -1.0

    # f = -size * lp0 * lp1 / (lp1 + c), where c = 1e-8
    denom = lp1 + EPS_DENOM
    df_dlp1 = -size * lp0 * EPS_DENOM / (denom * denom)
    df_dlp0 = -size * lp1 / denom

    code_dmu0 = df_dlp1 * dlp1_dmu0
    code_dls0 = df_dlp0 * dlp0_dls0 + df_dlp1 * dlp1_dls0
    true_dmu0 = -dlp1_dmu0
    true_dls0 = -dlp1_dls0
    return code_dmu0, code_dls0, true_dmu0, true_dls0


def central_diff(fn, val: float, h: float) -> float:
    return (fn(val + h) - fn(val - h)) / (2.0 * h)


def run_case(label: str, d: int, mu_val: float, ls_val: float, eps_val: float, h: float = 1e-6) -> None:
    mu = [mu_val] * d
    ls = [ls_val] * d
    eps = [eps_val] * d
    lp0, lp1, code_se, true_e, dim_true_e = tdmpc2_pi_entropy_terms(mu, ls, eps)
    code_dmu_a, code_dls_a, true_dmu_a, true_dls_a = analytic_grads_mu0_ls0(mu, ls, eps)

    def f_code_mu(x: float) -> float:
        m = list(mu)
        m[0] = x
        return tdmpc2_pi_entropy_terms(m, ls, eps)[2]

    def f_code_ls(x: float) -> float:
        l_ = list(ls)
        l_[0] = x
        return tdmpc2_pi_entropy_terms(mu, l_, eps)[2]

    code_dmu_n = central_diff(f_code_mu, mu[0], h)
    code_dls_n = central_diff(f_code_ls, ls[0], h)
    residual = abs(code_se - (-d * lp0))
    closed_form_err = abs(d * lp0 * EPS_DENOM / (lp1 + EPS_DENOM))

    print(
        f"[{label}] d={d}, mu={mu_val:.6f}, log_std={ls_val:.4f}, "
        f"eps={eps_val:.4f}, tanh(u)={math.tanh(mu_val + eps_val * math.exp(ls_val)):.4f}"
    )
    print(f"  lp_before={lp0:.6f}, lp_after={lp1:.6f}")
    print(f"  true_entropy(-lp_after)     = {true_e:+.6f}")
    print(f"  d * true_entropy            = {dim_true_e:+.6f}")
    print(
        f"  code scaled_entropy         = {code_se:+.6f}  "
        f"(vs -d*lp_before={-d * lp0:+.6f}, |diff|={residual:.3e}, formula={closed_form_err:.3e})"
    )
    print(
        f"  d/d(mu[0]):      true={true_dmu_a:+.6f}, d*true={d * true_dmu_a:+.6f}, "
        f"code(analytic)={code_dmu_a:+.6e}, code(cd h={h:.0e})={code_dmu_n:+.6e}"
    )
    print(
        f"  d/d(log_std[0]): true={true_dls_a:+.6f}, d*true={d * true_dls_a:+.6f}, "
        f"code(analytic)={code_dls_a:+.6e}, code(cd h={h:.0e})={code_dls_n:+.6e}"
    )


def box_muller_pair(rng: random.Random) -> Tuple[float, float]:
    u1 = max(rng.random(), 1e-12)
    u2 = rng.random()
    r = math.sqrt(-2.0 * math.log(u1))
    theta = 2.0 * math.pi * u2
    return r * math.cos(theta), r * math.sin(theta)


def main() -> None:
    print("=== TD-MPC2 WorldModel.pi scaled_entropy verification (stdlib only) ===")
    # 1. Normal control: mu=0, eps=0 => tanh(u)=0, Jacobian ~ 0, lp_before ~ lp_after
    run_case("CONTROL", d=6, mu_val=0.0, ls_val=0.0, eps_val=0.0)
    print()

    # 2. Counterexample A: moderately saturated action (tanh(2.0) = 0.9640)
    run_case("COUNTEREXAMPLE_SATURATED", d=6, mu_val=2.0, ls_val=0.0, eps_val=0.0)
    print()

    # 3. Counterexample B: high-dim locomotion (Dog d=38, mu=1.5, ls=0.5, eps=0.0)
    run_case("COUNTEREXAMPLE_DOG_DIM38", d=38, mu_val=1.5, ls_val=0.5, eps_val=0.0)
    print()

    # 4. Counterexample C: exact zero-crossing pole (lp_after = 0 at typical action tanh(u)=0.7753)
    mu_pole = math.atanh(math.sqrt(1.0 - math.exp(-HALF_LOG_2PI) + EPS_SQUASH))
    run_case("COUNTEREXAMPLE_POLE_EXACT", d=6, mu_val=mu_pole, ls_val=0.0, eps_val=0.0, h=1e-10)
    print()
    run_case("COUNTEREXAMPLE_POLE_OFFSET_1E-4", d=6, mu_val=mu_pole + 1e-4, ls_val=0.0, eps_val=0.0, h=1e-7)
    print()

    # 5. Exact algebraic identity check across varying d, mu, log_std, eps
    rng = random.Random(20261230)
    max_id_err = 0.0
    for d in (1, 4, 6, 21, 38):
        for _ in range(10):
            mu = [rng.gauss(0.0, 1.5) for _ in range(d)]
            ls = [rng.uniform(-4.0, 1.5) for _ in range(d)]
            eps = [rng.gauss(0.0, 1.0) for _ in range(d)]
            lp0, lp1, code_se, _, _ = tdmpc2_pi_entropy_terms(mu, ls, eps)
            expected = -d * lp0 * lp1 / (lp1 + EPS_DENOM)
            max_id_err = max(max_id_err, abs(code_se - expected))
    print(
        f"[IDENTITY_CHECK] 50 random cases across d in {{1,4,6,21,38}}: "
        f"max |code_se - (-d*lp0*lp1/(lp1+1e-8))| = {max_id_err:.3e}"
    )
    print()

    # 6. Random batch statistics (d=6, mu~N(0, 1.5^2), log_std=0.0, N=4096)
    rng = random.Random(42)
    n_samples = 4096
    sign_mismatch = 0
    near_zero_01 = 0
    near_zero_001 = 0
    sum_true = 0.0
    sum_dim_true = 0.0
    sum_code = 0.0
    for _ in range(n_samples):
        mu, eps = [], []
        for _ in range(3):
            a, b = box_muller_pair(rng)
            mu.extend([1.5 * a, 1.5 * b])
            c, e = box_muller_pair(rng)
            eps.extend([c, e])
        ls = [0.0] * 6
        _, lp1, code_se, true_e, dim_true_e = tdmpc2_pi_entropy_terms(mu, ls, eps)
        if code_se * true_e < 0.0:
            sign_mismatch += 1
        if abs(lp1) < 0.1:
            near_zero_01 += 1
        if abs(lp1) < 0.01:
            near_zero_001 += 1
        sum_true += true_e
        sum_dim_true += dim_true_e
        sum_code += code_se
    print(f"[MONTE_CARLO] d=6, mu~N(0,1.5^2), log_std=0.0, N={n_samples} (stdlib Box-Muller):")
    print(f"  sign(code_scaled_entropy) != sign(true_entropy): {sign_mismatch}/{n_samples} ({100.0 * sign_mismatch / n_samples:.1f}%)")
    print(f"  |lp_after| < 0.1:  {near_zero_01}/{n_samples} ({100.0 * near_zero_01 / n_samples:.2f}%)")
    print(f"  |lp_after| < 0.01: {near_zero_001}/{n_samples} ({100.0 * near_zero_001 / n_samples:.2f}%)")
    print(
        f"  mean(true_entropy)={sum_true / n_samples:+.4f}, "
        f"mean(d*true_entropy)={sum_dim_true / n_samples:+.4f}, "
        f"mean(code_scaled_entropy)={sum_code / n_samples:+.4f}"
    )
    print()

    # 7. Related context (not primary claim): multitask masked zero dims in same block (world_model.py:160-168)
    lp0_full, _, code_full, true_full, _ = tdmpc2_pi_entropy_terms(
        mu=[0.0] * 6, log_std=[0.0] * 6, eps=[0.0] * 6, action_dims=1.0
    )
    lp0_valid, _, code_valid, true_valid, _ = tdmpc2_pi_entropy_terms(
        mu=[0.0], log_std=[0.0], eps=[0.0], action_dims=1.0
    )
    print("[RELATED_MULTITASK_MASK] A_valid=1 padded to A_max=6 (mu=0, log_std=0, eps=0):")
    print(f"  valid-only (d=1):   lp_before={lp0_valid:+.6f}, true_entropy={true_valid:+.6f}, code_scaled_entropy={code_valid:+.6f}")
    print(f"  masked 5 zeros (6): lp_before={lp0_full:+.6f}, true_entropy={true_full:+.6f}, code_scaled_entropy={code_full:+.6f}")
    print(
        f"  spurious shift from 5 masked dims = {true_full - true_valid:+.6f} "
        f"(5 * 0.5*ln(2pi) - 5*ln(1+1e-6) = {5 * (HALF_LOG_2PI - math.log(1 + EPS_SQUASH)):+.6f})"
    )


if __name__ == "__main__":
    main()
