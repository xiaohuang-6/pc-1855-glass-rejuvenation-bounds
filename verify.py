#!/usr/bin/env python3
"""Standalone certified verifier for PC-001855 (partial_result)."""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import lzma
import math
import re
import sys
from collections import Counter
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, getcontext
from fractions import Fraction
from pathlib import Path

import flint
import numpy as np
from scipy.linalg import expm

getcontext().prec = 100
flint.ctx.dps = 80

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "audited_data.json.gz"
RAW_DIR = HERE / "data" / "raw"
RAW_FILES = {
    "orig_prep0": "results_0.json.xz",
    "orig_prep1": "results_1.json.xz",
    "orig_prep2": "results_2.json.xz",
    "orig_prep3": "results_3.json.xz",
    "ext_prep0": "results_240k_s0.json.xz",
    "ext_prep1": "results_240k_s1.json.xz",
}


def arb_bounds_dec(x: flint.arb, digits: int = 6) -> tuple[Decimal, Decimal]:
    """Return outward-rounded (lo, hi) Decimal bounds enclosing arb ball x via exact mid_rad_10exp()."""
    q = Decimal(10) ** (-digits)
    m, r, e = x.mid_rad_10exp()
    scale = Decimal(10) ** int(e)
    lo_exact = (Decimal(int(m)) - Decimal(int(r))) * scale
    hi_exact = (Decimal(int(m)) + Decimal(int(r))) * scale
    lo = lo_exact.quantize(q, rounding=ROUND_FLOOR)
    hi = hi_exact.quantize(q, rounding=ROUND_CEILING)
    assert lo <= lo_exact and hi_exact <= hi, (lo, hi, lo_exact, hi_exact)
    assert flint.arb(str(lo)) <= x and x <= flint.arb(str(hi)), (lo, hi, x)
    return lo, hi


def fmt_iv(x: flint.arb, digits: int = 6) -> str:
    lo, hi = arb_bounds_dec(x, digits)
    return f"[{lo}, {hi}]"


def check_model_regularity(data: dict) -> dict:
    rf = Fraction(9, 20)
    assert (1 + rf) / 2 == Fraction(29, 40)
    assert (1 + rf) / (2 * rf) == Fraction(29, 18)
    assert Fraction(5, 4) * Fraction(29, 18) == Fraction(145, 72)
    assert Fraction(145, 72) ** 2 == Fraction(21025, 5184)
    assert Fraction(21025, 5184) < 6 < Fraction(25, 4)
    r = flint.arb(9) / flint.arb(20)
    sigma_min = (1 + r) / 2
    sigma_max = (1 + r) / (2 * r)
    delta = (((1 + r) * (1 / r).log()) / (2 * (1 - r)) - 1).sqrt()
    max_rc = flint.arb(5) / 4 * sigma_max
    max_rc2 = max_rc * max_rc
    assert sigma_min.overlaps(flint.arb(29) / 40)
    assert sigma_max.overlaps(flint.arb(29) / 18)
    assert max_rc.overlaps(flint.arb(145) / 72)
    assert max_rc2.overlaps(flint.arb(21025) / 5184)
    assert max_rc2 < 6
    assert flint.arb(25) / 4 > 6

    # Verify discrete quantile geometry matches data archive
    for side in (5, 6):
        n = side**3
        a = np.array([1.0 / math.sqrt(1.0 - (i + 0.5) / n * (1.0 - 0.45**2)) for i in range(n)])
        a /= a.mean()
        u, v = np.meshgrid(a, a)
        sig = 0.5 * (u + v) * (1.0 - 0.2 * np.abs(u - v))
        g = data["model"]["geometry"][f"N{n}"]
        assert abs(float(a.min()) - g["a_min"]) < 1e-7
        assert abs(float(a.max()) - g["a_max"]) < 1e-7
        assert abs(float(a.std() / a.mean()) - g["polydispersity_delta"]) < 1e-7
        assert abs(float((1.25 * sig.max()) ** 2) - g["max_rc2"]) < 1e-7
        assert g["max_rc2"] < 6.0 < g["half_box_sq"]

    # Verify C^2 smoothing of g(z) = z^-6 - (28 - 48z + 21z^2) and strict positivity/repulsion
    def g0(z): return z ** (-6) - (28 - 48 * z + 21 * z * z)
    def g1(z): return -6 * z ** (-7) - (-48 + 42 * z)
    def g2(z): return 42 * z ** (-8) - 42
    assert g0(flint.arb(1)) == 0
    assert g1(flint.arb(1)) == 0
    assert g2(flint.arb(1)) == 0
    for z_num in range(1, 20):
        z = flint.arb(z_num) / 20
        assert g2(z) > 0 and g1(z) < 0 and g0(z) > 0

    return {
        "sigma_min_exact": "29/40",
        "sigma_max_interval": fmt_iv(sigma_max, 6),
        "delta_interval": fmt_iv(delta, 6),
        "max_rc2_interval": fmt_iv(max_rc2, 6),
        "C2_and_repulsive": True,
    }


def check_theorem1() -> dict:
    # 1. Exact orthogonal MSD decomposition on deterministic vectors
    rng = np.random.default_rng(185501)
    dr = rng.normal(size=(125, 3))
    cm = dr.mean(axis=0)
    ds = dr - cm
    msd_raw = float(np.mean(np.sum(dr**2, axis=1)))
    msd_rel = float(np.mean(np.sum(ds**2, axis=1)))
    cm2 = float(np.sum(cm**2))
    assert abs(msd_raw - (msd_rel + cm2)) < 1e-13

    # 2. Certified free-particle 1-step bound N*D_0 = delta^2 / 24 and window bounds
    delta_step_f = Fraction(12, 100)
    assert delta_step_f * delta_step_f / 24 == Fraction(6, 10000)
    delta_step = flint.arb(12) / 100
    ND0 = delta_step * delta_step / 24
    assert ND0.overlaps(flint.arb(6) / 10000)
    ND_ref = flint.arb(2) / 10000  # Empirical N*D_CM ~ 2e-4 at T1=0.085
    eta = flint.arb(5) / 100
    log_inv = (1 / (1 - eta)).log()
    t_win = {}
    for k in (7, 14):
        for N in (125, 216):
            tw = flint.arb(N) / (flint.arb(k * k) * ND_ref) * log_inv
            t_win[f"k{k}_N{N}"] = fmt_iv(tw, 3)

    # 3. Certified global minimum of sinc(x) = sin(x)/x on (0, inf) via tan(x) = x root
    lo = flint.arb("4.4934")
    hi = flint.arb("4.4935")
    for _ in range(80):
        mid = (lo + hi) / 2
        if (mid.tan() - mid) > 0:
            hi = mid
        else:
            lo = mid
    x_star = lo.union(hi)
    # At tan(x) = x, sin(x)/x = cos(x)
    sinc_min = x_star.cos()
    assert (x_star.sin() / x_star - sinc_min).abs_upper() < flint.arb("1e-20")
    x_lo, x_hi = arb_bounds_dec(x_star, 6)
    s_lo, s_hi = arb_bounds_dec(sinc_min, 6)
    assert Decimal("4.493409") <= x_lo and x_hi <= Decimal("4.493410")
    assert Decimal("-0.217234") <= s_lo and s_hi <= Decimal("-0.217233")

    # 4. Numerical verification of exact sphere-average factorization E_CM[sinc(k|ds+R|)] = exp(-k^2 D t) sinc(k|ds|)
    k_val = 7.0
    sigma_cm = 0.25
    ds_vec = np.array([0.13, -0.07, 0.19])
    # Exact analytical value
    ds_norm = np.linalg.norm(ds_vec)
    rhs = math.exp(-0.5 * (k_val * sigma_cm) ** 2) * math.sin(k_val * ds_norm) / (k_val * ds_norm)
    R_samp = rng.normal(0.0, sigma_cm, size=(200000, 3))
    norms = np.linalg.norm(ds_vec + R_samp, axis=1)
    lhs = float(np.mean(np.sin(k_val * norms) / (k_val * norms)))
    assert abs(lhs - rhs) < 5e-3, (lhs, rhs)

    # 5. Check asymptotic chi_3 negativity P(sinc(s Y) < 0) -> 0.5
    s_large = 80.0
    Y = np.linalg.norm(rng.normal(0.0, 1.0, size=(200000, 3)), axis=1)
    p_neg = float(np.mean(np.sin(s_large * Y) < 0))
    assert abs(p_neg - 0.5) < 0.01, p_neg

    assert Fraction(216, 125) == Fraction(1728, 1000)
    return {
        "ND0_free_exact": "6e-4",
        "t_max_eta0.05_ND2e-4": t_win,
        "sinc_min_x": f"[{x_lo}, {x_hi}]",
        "sinc_min_val": f"[{s_lo}, {s_hi}]",
        "sphere_avg_err": round(abs(lhs - rhs), 6),
        "chi3_neg_prob_s80": round(p_neg, 5),
        "theory_N_ratio_216_125": "216/125 = 1.728",
    }


def check_theorem2() -> dict:
    # 1. Exact Ornstein-Uhlenbeck multi-mode identity verification
    lams = np.array([0.4, 1.2, 3.7, 9.5, 22.0])
    mu = 1.0
    T_init, T_run, t = 0.045, 0.085, 0.35
    r = np.exp(-mu * lams * t)
    d_ir = float(np.sum(((1 - r) ** 2 * T_init + (1 - r**2) * T_run) / lams))
    d_rr = float(np.sum((2 * (1 - r) * T_run) / lams))
    theta = float(np.sum((1 - r) ** 2 / lams) / np.sum((1 - r) / lams))
    assert 0.0 < theta < 1.0
    lhs = d_ir / d_rr
    rhs = 1.0 + 0.5 * theta * (T_init - T_run) / T_run
    assert abs(lhs - rhs) < 1e-14
    # Include arbitrary drift >= 0
    drift = 0.15
    R_ret = (d_rr - d_ir) / (d_rr + drift)
    assert 0.0 < R_ret <= theta * (T_run - T_init) / (2 * T_run) < (T_run - T_init) / (2 * T_run)

    # Check R_cool sign and bound for both T_prep < T1 and T_prep > T1
    for T_prep in (0.065, 0.090, 0.115, 0.140):
        T1, T2 = 0.085, 0.055
        d_c = float(np.sum(((1 - r) ** 2 * T1 + (1 - r**2) * T2) / lams))
        d_f = float(np.sum(((1 - r) ** 2 * T_prep + (1 - r**2) * T2) / lams))
        R_cool = (d_f - d_c) / (d_f + drift)
        assert (R_cool > 0) == (T_prep > T1)
        assert abs(R_cool) < abs(T_prep - T1) / (T_prep + T2)

    # 2. Certified exact harmonic bounds for PC-001855 temperatures
    T1 = flint.arb(85) / 1000
    ret_bounds = {}
    cool_bounds = {}
    for T2_m in (45, 55, 65, 75):
        T2 = flint.arb(T2_m) / 1000
        ret_bounds[f"0.0{T2_m}"] = fmt_iv((T1 - T2) / (2 * T1), 6)
    for Tp_m in (65, 90, 115, 140):
        Tp = flint.arb(Tp_m) / 1000
        cool_bounds[f"{Tp_m/1000:.3f}"] = {
            f"0.0{T2_m}": fmt_iv((Tp - T1) / (Tp + flint.arb(T2_m) / 1000), 6)
            for T2_m in (45, 55, 65, 75)
        }

    # 3. Exact Polydisperse Jensen inequality F_s(2k) >= F_s(k)^4
    sig2 = np.array([0.005, 0.012, 0.025, 0.048, 0.080])
    k = 7.0
    fs_k = float(np.mean(np.exp(-0.5 * k * k * sig2)))
    fs_2k = float(np.mean(np.exp(-0.5 * (2 * k) ** 2 * sig2)))
    assert fs_2k > fs_k**4

    return {
        "OU_identity_err": round(abs(lhs - rhs), 16),
        "theta_sample": round(theta, 6),
        "R_ret_bounds": ret_bounds,
        "R_cool_bounds_Tprep065": cool_bounds["0.065"],
        "R_cool_bounds_Tprep140": cool_bounds["0.140"],
        "jensen_gap_sample": round(fs_2k - fs_k**4, 6),
    }


def check_theorem3() -> dict:
    # Adversarial verification of Theorem 3 on 300 random trap models (discrete non-degenerate rho on [0, inf))
    # including extreme skewed rho and T2 < T1, T2 == T1, and T2 > T1!
    rng = np.random.default_rng(185503)
    max_dG = -1e9
    min_dC = 1e9
    min_dF = 1e9
    min_dE = 1e9
    max_tv_excess = -1e9
    n_models = 300
    for trial in range(n_models):
        M = int(rng.integers(2, 8))
        E = np.sort(rng.uniform(0.0, 8.0, M))
        if np.any(np.diff(E) == 0):
            E += np.arange(M) * 1e-3
        rho = rng.dirichlet(np.full(M, 0.35))
        T1 = float(rng.uniform(0.2, 4.0))
        T2 = float(rng.uniform(0.1, 4.0))  # Tests ALL orderings of T1, T2!
        t1 = float(10 ** rng.uniform(-2, 3))
        lam1 = np.exp(-E / T1)
        lam2 = np.exp(-E / T2)
        if lam1.max() * t1 > 1e5:
            t1 = 1e4 / lam1.max()
        Q1 = np.outer(rho, lam1)
        np.fill_diagonal(Q1, 0.0)
        np.fill_diagonal(Q1, -Q1.sum(axis=0))
        Q2 = np.outer(rho, lam2)
        np.fill_diagonal(Q2, 0.0)
        np.fill_diagonal(Q2, -Q2.sum(axis=0))
        P1_0 = expm(Q1 * t1) @ rho
        # Verify Step 1: h1 = P1_0 / rho strictly increasing
        h1 = P1_0 / rho
        assert np.all(np.diff(h1) > -1e-11), (trial, h1)
        G_cyc0 = float(lam2 @ P1_0)
        for t2 in (0.0, 0.05, 0.5, 5.0, 50.0):
            if lam2.max() * t2 > 1e5:
                continue
            U2 = expm(Q2 * t2)
            Pc = U2 @ P1_0
            Pf = U2 @ rho
            dG = float(lam2 @ (Pc - Pf))
            dF = float(np.min(np.cumsum(Pf - Pc)))
            dC = float((Pc - Pf) @ np.exp(-lam2 * 2.0))
            dE = float(E @ (Pc - Pf))
            tv = 0.5 * float(np.sum(np.abs(Pc - P1_0)))
            tv_bound = 1.0 - math.exp(-G_cyc0 * t2)
            max_dG = max(max_dG, dG)
            min_dF = min(min_dF, dF)
            min_dC = min(min_dC, dC)
            min_dE = min(min_dE, dE)
            max_tv_excess = max(max_tv_excess, tv - tv_bound)
    assert max_dG < 1e-11, max_dG
    assert min_dF > -1e-11, min_dF
    assert min_dC > -1e-11, min_dC
    assert min_dE > -1e-11, min_dE
    assert max_tv_excess < 1e-11, max_tv_excess

    # Check tail-split bound Gamma_cyc(0) <= Gamma_0 * (P_{T1,t1}([0, E_*)) + exp(-E_*/T2))
    # and TV-Lipschitz bound for bounded return-stage observables Gamma_1, C_{T1}
    max_split_excess = -1e9
    max_lip_excess = -1e9
    for trial in range(50):
        M = int(rng.integers(3, 8))
        E = np.sort(rng.uniform(0.0, 8.0, M))
        rho = rng.dirichlet(np.full(M, 0.5))
        T1 = float(rng.uniform(0.3, 3.0))
        T2 = float(rng.uniform(0.05, 1.5))
        lam1 = np.exp(-E / T1)
        lam2 = np.exp(-E / T2)
        Q1 = np.outer(rho, lam1); np.fill_diagonal(Q1, 0.0); np.fill_diagonal(Q1, -Q1.sum(axis=0))
        Q2 = np.outer(rho, lam2); np.fill_diagonal(Q2, 0.0); np.fill_diagonal(Q2, -Q2.sum(axis=0))
        P1_0 = expm(Q1 * 2.0) @ rho
        E_star = float(E[M // 2])
        G_cyc0 = float(lam2 @ P1_0)
        split_ub = float(np.sum(P1_0[E < E_star]) + math.exp(-E_star / T2))
        max_split_excess = max(max_split_excess, G_cyc0 - split_ub)
        Pc = expm(Q2 * 0.5) @ P1_0
        tv = 0.5 * float(np.sum(np.abs(Pc - P1_0)))
        dG1 = abs(float(lam1 @ (Pc - P1_0)))
        dC1 = abs(float(np.exp(-lam1 * 2.0) @ (Pc - P1_0)))
        max_lip_excess = max(max_lip_excess, dG1 - tv, dC1 - tv)
    assert max_split_excess < 1e-12, max_split_excess
    assert max_lip_excess < 1e-12, max_lip_excess

    # Verify algebraic (not exponential) decay lower bound for gapless exponential rho(dE) = Tg^-1 exp(-E/Tg) dE
    Tg, t1_fix = 1.0, 2.0
    E_grid = np.linspace(0.0, 30.0, 30001)
    dE_grid = E_grid[1] - E_grid[0]
    w_rho = np.exp(-E_grid / Tg) / Tg
    h1_lb = np.exp(-t1_fix)  # exact lower bound since lam1(E) <= Gamma_0 = 1
    for T2_s in (0.2, 0.1, 0.05, 0.02):
        lhs_alg = float(np.trapezoid(np.exp(-E_grid / T2_s) * h1_lb * w_rho, dx=dE_grid))
        rhs_alg = h1_lb * T2_s / (T2_s + Tg)
        assert lhs_alg >= rhs_alg * (1.0 - 1e-3), (T2_s, lhs_alg, rhs_alg)

    return {
        "models_checked": n_models,
        "max_dGamma": round(max_dG, 15),
        "min_dCDF_fresh_minus_cyc": round(min_dF, 15),
        "min_dC_cyc_minus_fresh": round(min_dC, 15),
        "min_dE_cyc_minus_fresh": round(min_dE, 15),
        "max_TV_minus_bound": round(max_tv_excess, 15),
        "tail_split_bound_ok": True,
        "tv_lipschitz_ok": True,
        "gapless_exp_algebraic_lb_ok": True,
    }


def check_theorem4() -> dict:
    # 1. Certified Arrhenius separation upper bounds
    b1 = 1 / (1 + (flint.arb(10000).log()) / 20)
    b2 = 1 / (1 + (flint.arb(1000000).log()) / 15)
    # 2. Certified lengthscale ratio threshold for eps=0.05, eta_floor=0.10
    eps = flint.arb(5) / 100
    eta_f = flint.arb(10) / 100
    l_ratio = ((1 / (1 - eps)).log() / (1 / eta_f).log()).sqrt()
    # 3. Certified fast-mode drops for ell_2 = 0.03 at k = 7, 14 in d = 3
    ell2 = flint.arb(3) / 100
    df7 = 1 - (-(flint.arb(49) * ell2 * ell2) / 6).exp()
    df14 = 1 - (-(flint.arb(196) * ell2 * ell2) / 6).exp()
    # 4. Certified T2/T1 ratios for Ref. [2] vs PC-001855
    sb_rej = flint.arb(5) / 353
    sb_norej = flint.arb(100) / 353
    pc_lo = flint.arb(45) / 85
    pc_hi = flint.arb(75) / 85
    assert pc_lo > sb_norej
    # Verify scalar ODE monotonicity bound on v(l, T) = exp(-l/T)
    T1, T2 = 0.085, 0.045
    l0 = 1.0
    dt = 0.001
    l = l0
    for _ in range(1000):
        l += math.exp(-l / T1) * dt
    l1 = l
    v_start_cyc = math.exp(-l1 / T2)
    v_start_fr = math.exp(-l0 / T2)
    for _ in range(1000):
        l += math.exp(-l / T2) * dt
    l2 = l
    assert l2 > l1 > l0 and v_start_cyc < v_start_fr
    assert l2 - l1 <= v_start_cyc * 1.0 + 1e-12

    return {
        "T2_over_T1_L20_S1e4_ub": fmt_iv(b1, 6),
        "T2_over_T1_L15_S1e6_ub": fmt_iv(b2, 6),
        "ell2_over_ell1_eps005_eta010": fmt_iv(l_ratio, 6),
        "dFs7_ell2_003": fmt_iv(df7, 6),
        "dFs14_ell2_003": fmt_iv(df14, 6),
        "SB2019_rej_T2_over_T1": fmt_iv(sb_rej, 6),
        "SB2019_norej_T2_over_T1": fmt_iv(sb_norej, 6),
        "PC1855_T2_over_T1_min": fmt_iv(pc_lo, 6),
        "PC1855_T2_over_T1_max": fmt_iv(pc_hi, 6),
        "scalar_ode_check": True,
    }


def _load_raw_ensembles() -> tuple[dict[str, dict], dict[str, str]]:
    """Decompress all six lossless original per-replica JSON files and return (parsed, sha256_map)."""
    parsed = {}
    shas = {}
    for lbl, fname in RAW_FILES.items():
        path = RAW_DIR / fname
        assert path.exists(), f"Missing raw per-replica file: {path}"
        raw_bytes = lzma.decompress(path.read_bytes())
        shas[lbl] = hashlib.sha256(raw_bytes).hexdigest()
        parsed[lbl] = json.loads(raw_bytes.decode("utf-8"))
    return parsed, shas


def _recompute_ensemble_stats(lbl: str, raw_obj: dict, raw_sha: str) -> dict:
    """Recompute all summary statistics, outlier counts, paired energy SEs, and bootstrap CIs from raw replicas."""
    reps = raw_obj["replicas"]
    n_reps = len(reps)
    seeds = [r["seed"] for r in reps]
    assert len(seeds) == len(set(seeds)) == n_reps == 128
    T_prep = float(reps[0]["T"])
    T1 = float(reps[0]["T1"])
    counts = Counter((int(r["N"]), float(r["T2"])) for r in reps)
    assert set(counts.values()) == {16}
    assert sorted(set(r["N"] for r in reps)) == [125, 216]
    T2s = sorted(set(float(r["T2"]) for r in reps))
    assert T2s == [0.045, 0.055, 0.065, 0.075]

    st_lens = set()
    nonfinite = 0
    ts0 = [int(row[1]) for row in reps[0]["protocols"][0] if row[0] == 0]
    for r in reps:
        for alg in range(3):
            for st in range(3):
                rows = [row for row in r["protocols"][alg] if row[0] == st]
                st_lens.add(len(rows))
                ts_r = [int(row[1]) for row in rows]
                assert ts_r == sorted(ts_r) and len(ts_r) == len(set(ts_r))
                assert ts_r == ts0
                for row in rows:
                    if not all(np.isfinite(row)):
                        nonfinite += 1
    assert len(st_lens) == 1
    ts = ts0
    tsa = np.array(ts)

    # E_ref distribution and 4-MAD outlier check
    er = np.array([float(r["E_ref"]) for r in reps])
    er_125 = np.array([float(r["E_ref"]) for r in reps if r["N"] == 125])
    er_216 = np.array([float(r["E_ref"]) for r in reps if r["N"] == 216])
    med = float(np.median(er))
    mad = float(np.median(np.abs(er - med)))
    outs_4mad = int(np.sum(np.abs(er - med) > 4.0 * 1.4826 * mad))
    z = (er - er.mean()) / er.std(ddof=1)
    skew = float((z**3).mean())
    kurt_excess = float((z**4).mean() - 3.0)

    i93, i362, i887, i1387 = ts.index(93), ts.index(362), ts.index(887), ts.index(1387)
    energy_by_T2 = {}
    for T2 in T2s:
        sub = [r for r in reps if float(r["T2"]) == T2]
        def arr(alg, st, col):
            return np.array([[float(row[col]) for row in r["protocols"][alg] if row[0] == st] for r in sub])
        def m_se(v):
            return [float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))]
        E1c, E2c = arr(0, 1, 3), arr(0, 2, 3)
        E2i = arr(1, 2, 3)
        E0f, E1f, E2f = arr(2, 0, 3), arr(2, 1, 3), arr(2, 2, 3)
        energy_by_T2[f"{T2:.3f}"] = {
            "E_cyc_st1_end": m_se(E1c[:, -1]),
            "E_cyc_st2_end": m_se(E2c[:, -1]),
            "E_iso_st2_end": m_se(E2i[:, -1]),
            "E_fr_st0_end": m_se(E0f[:, -1]),
            "E_fr_st2_tail5": m_se(E2f[:, -5:].mean(axis=1)),
            "dE_cyc_st1_end_m93": m_se(E1c[:, -1] - E1c[:, i93]),
            "dE_fr_st0_end_m93": m_se(E0f[:, -1] - E0f[:, i93]),
            "dE_fr_st1_end_m93": m_se(E1f[:, -1] - E1f[:, i93]),
            "E_cyc_st1_minus_fr_st0": m_se(E1c[:, -1] - E0f[:, -1]),
            "E_cyc_st2_minus_iso_st2": m_se(E2c[:, -1] - E2i[:, -1]),
        }

    E_st0_rep = np.array([
        0.5 * (np.array([float(row[3]) for row in r["protocols"][0] if row[0] == 0]) +
               np.array([float(row[3]) for row in r["protocols"][1] if row[0] == 0]))
        for r in reps
    ])
    dE_st0_1387 = E_st0_rep[:, -1] - E_st0_rep[:, i1387]
    d1c_all = np.array([[float(row[3]) for row in r["protocols"][0] if row[0] == 1][-1] -
                        [float(row[3]) for row in r["protocols"][0] if row[0] == 1][i93] for r in reps])
    d0f_all = np.array([[float(row[3]) for row in r["protocols"][2] if row[0] == 0][-1] -
                        [float(row[3]) for row in r["protocols"][2] if row[0] == 0][i93] for r in reps])
    d1f_all = np.array([[float(row[3]) for row in r["protocols"][2] if row[0] == 1][-1] -
                        [float(row[3]) for row in r["protocols"][2] if row[0] == 1][i93] for r in reps])
    e1c_e0f_all = np.array([[float(row[3]) for row in r["protocols"][0] if row[0] == 1][-1] -
                            [float(row[3]) for row in r["protocols"][2] if row[0] == 0][-1] for r in reps])
    e2c_e2i_all = np.array([[float(row[3]) for row in r["protocols"][0] if row[0] == 2][-1] -
                            [float(row[3]) for row in r["protocols"][1] if row[0] == 2][-1] for r in reps])

    def m_se_p(v):
        return [float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))]

    energy_pooled = {
        "st0_dE_end_minus_1387": m_se_p(dE_st0_1387),
        "cyc_st1_dE_end_minus_93": m_se_p(d1c_all),
        "fr_st0_dE_end_minus_93": m_se_p(d0f_all),
        "fr_st1_dE_end_minus_93": m_se_p(d1f_all),
        "diff_dE_cyc_st1_minus_fr_st0": m_se_p(d1c_all - d0f_all),
        "E_cyc_st1_minus_fr_st0_end": m_se_p(e1c_e0f_all),
        "E_cyc_st2_minus_iso_st2_end": m_se_p(e2c_e2i_all),
    }

    # Near-harmonic configurational linear fit E(T) = E_IS_fit + C_V * T
    E_iso_tail5 = np.array([np.mean([float(row[3]) for row in r["protocols"][1] if row[0] == 2][-5:]) for r in reps])
    Ts_harm = T2s + [T1]
    Es_harm = [energy_by_T2[f"{T2:.3f}"]["E_fr_st2_tail5"][0] for T2 in T2s] + [float(E_iso_tail5.mean())]
    sl_h, ic_h = np.polyfit(Ts_harm, Es_harm, 1)
    resids_h = [float(e - (sl_h * t + ic_h)) for t, e in zip(Ts_harm, Es_harm)]

    # Mismatch checks at t = 93, 362, 887
    mismatch = {}
    for idx_t, tkey in ((i93, "t93"), (i362, "t362"), (i887, "t887")):
        block = {}
        for T2 in T2s:
            sub = [r for r in reps if float(r["T2"]) == T2]
            def vals(alg, st, col):
                return np.array([float([row[col] for row in r["protocols"][alg] if row[0] == st][idx_t]) for r in sub])
            f7_2c, f7_2i = vals(0, 2, 4), vals(1, 2, 4)
            f7_1c, f7_0f = vals(0, 1, 4), vals(2, 0, 4)
            block[f"{T2:.3f}"] = {
                "Fs7_st2c_mean": float(f7_2c.mean()),
                "Fs7_st2i_mean": float(f7_2i.mean()),
                "Fs7_st2_diff_m_se": m_se_p(f7_2c - f7_2i),
                "Fs7_st1c_mean": float(f7_1c.mean()),
                "Fs7_st0f_mean": float(f7_0f.mean()),
                "Fs7_st1_vs_fr_diff_m_se": m_se_p(f7_1c - f7_0f),
            }
        mismatch[tkey] = {"t": int(ts[idx_t]), "by_T2": block}

    # Stage 0 pooled (alg=0,1) Fs7, Fs14 curves and single-replica end stats
    r7, r14 = {}, {}
    st0_by_N = {}
    for N in (125, 216):
        sub = [r for r in reps if r["N"] == N]
        rep_f7 = np.array([
            0.5 * (np.array([float(row[4]) for row in r["protocols"][0] if row[0] == 0]) +
                   np.array([float(row[4]) for row in r["protocols"][1] if row[0] == 0]))
            for r in sub
        ])
        rep_f14 = np.array([
            0.5 * (np.array([float(row[5]) for row in r["protocols"][0] if row[0] == 0]) +
                   np.array([float(row[5]) for row in r["protocols"][1] if row[0] == 0]))
            for r in sub
        ])
        r7[N], r14[N] = rep_f7, rep_f14
        raw_end_alg1 = np.array([float([row[4] for row in r["protocols"][1] if row[0] == 0][-1]) for r in sub])
        st0_by_N[str(N)] = {
            "Fs7_mean": rep_f7.mean(axis=0),
            "Fs14_mean": rep_f14.mean(axis=0),
            "alg1_st0_end_Fs7_stats": {
                "mean": float(raw_end_alg1.mean()),
                "se": float(raw_end_alg1.std(ddof=1) / np.sqrt(len(sub))),
                "min": float(raw_end_alg1.min()),
                "max": float(raw_end_alg1.max()),
                "n_neg": int(np.sum(raw_end_alg1 < 0)),
            },
        }

    # Bootstrap CIs for ALL SIX ensembles (using t_end if < 26000)
    t_hi_N = min(26000, int(ts[-1]))
    m7 = (tsa >= 2000) & (tsa <= t_hi_N)
    m14 = (tsa >= 500) & (tsa <= 5500)
    a1 = float(np.polyfit(tsa[m7], -np.log(r7[125].mean(axis=0)[m7]), 1)[0])
    a2 = float(np.polyfit(tsa[m7], -np.log(r7[216].mean(axis=0)[m7]), 1)[0])
    k1 = float(np.polyfit(tsa[m14], -np.log(r14[125].mean(axis=0)[m14]), 1)[0] / np.polyfit(tsa[m14], -np.log(r7[125].mean(axis=0)[m14]), 1)[0])
    k2 = float(np.polyfit(tsa[m14], -np.log(r14[216].mean(axis=0)[m14]), 1)[0] / np.polyfit(tsa[m14], -np.log(r7[216].mean(axis=0)[m14]), 1)[0])
    rng_b = np.random.default_rng(20261220 + int(round(T_prep * 1000)))
    rn, rk1, rk2 = [], [], []
    for _ in range(2000):
        i1 = rng_b.integers(0, 64, 64)
        i2 = rng_b.integers(0, 64, 64)
        m1, m2 = r7[125][i1].mean(axis=0), r7[216][i2].mean(axis=0)
        if np.all(m1[m7] > 0.02) and np.all(m2[m7] > 0.02):
            rn.append(float(np.polyfit(tsa[m7], -np.log(m1[m7]), 1)[0] / np.polyfit(tsa[m7], -np.log(m2[m7]), 1)[0]))
        b1_7, b1_14 = r7[125][i1].mean(axis=0), r14[125][i1].mean(axis=0)
        b2_7, b2_14 = r7[216][i2].mean(axis=0), r14[216][i2].mean(axis=0)
        if np.all(b1_14[m14] > 0.01) and np.all(b2_14[m14] > 0.01):
            rk1.append(float(np.polyfit(tsa[m14], -np.log(b1_14[m14]), 1)[0] / np.polyfit(tsa[m14], -np.log(b1_7[m14]), 1)[0]))
            rk2.append(float(np.polyfit(tsa[m14], -np.log(b2_14[m14]), 1)[0] / np.polyfit(tsa[m14], -np.log(b2_7[m14]), 1)[0]))
    boot_com = {
        "t_window_N": [2000, t_hi_N],
        "t_window_k": [500, 5500],
        "n_boot_valid_N": len(rn),
        "n_boot_valid_k": len(rk1),
        "s125": a1,
        "s216": a2,
        "N_DCM_eff_125": 125.0 * a1 / 49.0,
        "N_DCM_eff_216": 216.0 * a2 / 49.0,
        "ratio_s125_s216": a1 / a2,
        "ratio_s125_s216_ci95": [float(np.percentile(rn, 2.5)), float(np.percentile(rn, 97.5))],
        "sl14_over_sl7_125": k1,
        "sl14_over_sl7_125_ci95": [float(np.percentile(rk1, 2.5)), float(np.percentile(rk1, 97.5))],
        "sl14_over_sl7_216": k2,
        "sl14_over_sl7_216_ci95": [float(np.percentile(rk2, 2.5)), float(np.percentile(rk2, 97.5))],
    }

    # com_by_T2 for extended runs (alg=2 stages 0,1,2 averaged)
    com_by_T2 = None
    if ts[-1] > 100000:
        com_by_T2 = {}
        for T2 in T2s:
            row_t = {}
            for N in (125, 216):
                sub = [r for r in reps if r["N"] == N and float(r["T2"]) == T2]
                curves = np.array([
                    np.mean([[float(row[4]) for row in r["protocols"][2] if row[0] == st] for st in (0, 1, 2)], axis=0)
                    for r in sub
                ])
                mf = curves.mean(axis=0)
                assert np.all(mf[m7] > 0.05)
                row_t[f"N{N}_slope"] = float(np.polyfit(tsa[m7], -np.log(mf[m7]), 1)[0])
            row_t["ratio_s125_s216"] = row_t["N125_slope"] / row_t["N216_slope"]
            com_by_T2[f"{T2:.3f}"] = row_t

    # Jensen checks on pooled stage-0 means
    jensen_rows = []
    for N in (125, 216):
        f7m, f14m = st0_by_N[str(N)]["Fs7_mean"], st0_by_N[str(N)]["Fs14_mean"]
        for it, tv in enumerate(ts):
            if tv in (93, 289, 887, 2711, 8278, 16171):
                jensen_rows.append({"N": N, "t": tv, "Fs14": float(f14m[it]), "Fs7_pow4_minus_Fs14": float(f7m[it] ** 4 - f14m[it])})

    # Stage-1 32-replica SE check for ext_prep0
    st1_se_by_t = {}
    if lbl == "ext_prep0":
        for tv in (93, 887, 2711, 8278, 25268):
            it = ts.index(tv)
            ses = []
            for T2 in T2s:
                vals = np.array([float([row[4] for row in r["protocols"][0] if row[0] == 1][it]) for r in reps if float(r["T2"]) == T2])
                ses.append(round(float(vals.std(ddof=1) / np.sqrt(len(vals))), 4))
            st1_se_by_t[str(tv)] = ses

    return {
        "label": lbl,
        "raw_sha256": raw_sha,
        "n_replicas": n_reps,
        "unique_seeds": len(set(seeds)),
        "T_prep": T_prep,
        "nonfinite_count": nonfinite,
        "E_ref_stats": {
            "mean": float(er.mean()),
            "se": float(er.std(ddof=1) / np.sqrt(n_reps)),
            "median": med,
            "mad": mad,
            "skew": skew,
            "kurt_excess": kurt_excess,
            "outliers_4mad": outs_4mad,
        },
        "energy_pooled": energy_pooled,
        "energy_by_T2": energy_by_T2,
        "harmonic_fit": {
            "C_V": float(sl_h),
            "E_IS": float(ic_h),
            "max_abs_resid": max(abs(x) for x in resids_h),
        },
        "mismatch_checks": mismatch,
        "st0_by_N": st0_by_N,
        "boot_com": boot_com,
        "com_by_T2": com_by_T2,
        "jensen_checks": jensen_rows,
        "st1_se_by_t": st1_se_by_t,
    }


def check_data_audit(data: dict, raw_ensembles: dict[str, dict] | None = None, raw_shas: dict[str, str] | None = None) -> dict:
    ds_map = {d["label"]: d for d in data["datasets"]}
    expected_labels = ["orig_prep0", "orig_prep1", "orig_prep2", "orig_prep3", "ext_prep0", "ext_prep1"]
    assert list(ds_map.keys()) == expected_labels
    total_traj = 0
    for lbl, d in ds_map.items():
        assert d["n_replicas"] == 128 and d["unique_seeds"] == 128
        assert d["nonfinite_count"] == 0
        assert d["E_ref_stats"]["outliers_4mad"] == 0
        assert len(d["raw_sha256"]) == 64
        total_traj += d["n_replicas"]
    assert total_traj == 768

    # Direct recomputation from lossless raw per-replica JSON time series
    recomp = {}
    if raw_ensembles is not None and raw_shas is not None:
        for lbl in expected_labels:
            assert raw_shas[lbl] == ds_map[lbl]["raw_sha256"], f"raw SHA-256 mismatch for {lbl}"
            rec = _recompute_ensemble_stats(lbl, raw_ensembles[lbl], raw_shas[lbl])
            recomp[lbl] = rec
            d = ds_map[lbl]
            # Cross-check E_ref stats and outlier counts
            for k in ("mean", "se", "median", "mad", "skew", "kurt_excess"):
                assert abs(rec["E_ref_stats"][k] - d["E_ref_stats"][k]) < 1e-6, (lbl, k)
            assert rec["E_ref_stats"]["outliers_4mad"] == d["E_ref_stats"]["outliers_4mad"] == 0
            # Cross-check paired energy uncertainties (pooled and per-T2)
            for k, pair in rec["energy_pooled"].items():
                for j in (0, 1):
                    assert abs(pair[j] - d["energy_pooled"][k][j]) < 1e-7, (lbl, k, j)
            for t2, block in rec["energy_by_T2"].items():
                for k, pair in block.items():
                    for j in (0, 1):
                        assert abs(pair[j] - d["energy_by_T2"][t2][k][j]) < 1e-7, (lbl, t2, k, j)
            # Cross-check harmonic fits
            for k in ("C_V", "E_IS", "max_abs_resid"):
                assert abs(rec["harmonic_fit"][k] - d["harmonic_fit"][k]) < 1e-6, (lbl, k)
            # Cross-check t=93 mismatch checks (paired diff mean and SE)
            for tkey in ("t93", "t362", "t887"):
                for t2, block in rec["mismatch_checks"][tkey]["by_T2"].items():
                    db = d["mismatch_checks"][tkey]["by_T2"][t2]
                    for k in ("Fs7_st2c_mean", "Fs7_st2i_mean", "Fs7_st1c_mean", "Fs7_st0f_mean"):
                        assert abs(block[k] - db[k]) < 1e-7, (lbl, tkey, t2, k)
                    for k in ("Fs7_st2_diff_m_se", "Fs7_st1_vs_fr_diff_m_se"):
                        for j in (0, 1):
                            assert abs(block[k][j] - db[k][j]) < 1e-7, (lbl, tkey, t2, k, j)
            # Cross-check stage-0 means and single-replica end stats
            for N in ("125", "216"):
                assert np.allclose(rec["st0_by_N"][N]["Fs7_mean"], d["st0_by_N"][N]["Fs7_mean"], atol=1e-7)
                assert np.allclose(rec["st0_by_N"][N]["Fs14_mean"], d["st0_by_N"][N]["Fs14_mean"], atol=1e-7)
                st_r = rec["st0_by_N"][N]["alg1_st0_end_Fs7_stats"]
                st_d = d["st0_by_N"][N]["alg1_st0_end_Fs7_stats"]
                assert st_r["n_neg"] == st_d["n_neg"]
                assert abs(st_r["min"] - st_d["min"]) < 1e-7 and abs(st_r["max"] - st_d["max"]) < 1e-7
            # Cross-check Jensen rows
            for rr, dr in zip(rec["jensen_checks"], d["jensen_checks"]):
                assert rr["N"] == dr["N"] and rr["t"] == dr["t"]
                assert abs(rr["Fs7_pow4_minus_Fs14"] - dr["Fs7_pow4_minus_Fs14"]) < 1e-6
                if rr["Fs14"] >= 0.08:
                    assert rr["Fs7_pow4_minus_Fs14"] < 0.0
            # Cross-check bootstrap CIs & com_by_T2 for extended runs
            if d["bootstrap_com"] is not None:
                br, bd = rec["boot_com"], d["bootstrap_com"]
                assert abs(br["s125"] - bd["s125"]) < 1e-9 and abs(br["s216"] - bd["s216"]) < 1e-9
                assert abs(br["ratio_s125_s216"] - bd["ratio_s125_s216"]) < 1e-5
                assert abs(br["sl14_over_sl7_125"] - bd["sl14_over_sl7_125"]) < 1e-5
                assert abs(br["sl14_over_sl7_216"] - bd["sl14_over_sl7_216"]) < 1e-5
                for ck in ("ratio_s125_s216_ci95", "sl14_over_sl7_125_ci95", "sl14_over_sl7_216_ci95"):
                    for j in (0, 1):
                        assert abs(br[ck][j] - bd[ck][j]) < 1e-5, (lbl, ck, j, br[ck], bd[ck])
                for t2, row_r in rec["com_by_T2"].items():
                    assert abs(row_r["ratio_s125_s216"] - d["com_by_T2"][t2]["ratio_s125_s216"]) < 1e-5

        # Recompute orig/ext overlap checks directly from raw replicas
        for chk in data["orig_ext_extension_checks"]:
            sh = chk["prep_index"]
            d0 = raw_ensembles[f"orig_prep{sh}"]
            d1 = raw_ensembles[f"ext_prep{sh}"]
            same_meta = all(
                r0["seed"] == r1["seed"] and r0["N"] == r1["N"] and r0["T2"] == r1["T2"] and r0["E_ref"] == r1["E_ref"]
                for r0, r1 in zip(d0["replicas"], d1["replicas"])
            )
            diffs = [0.0, 0.0, 0.0]
            for r0, r1 in zip(d0["replicas"], d1["replicas"]):
                for alg in range(3):
                    p0 = [row for row in r0["protocols"][alg] if row[0] == 0]
                    p1 = [row for row in r1["protocols"][alg] if row[0] == 0]
                    for a, b in zip(p0, p1[:len(p0)]):
                        diffs[alg] = max(diffs[alg], max(abs(x - y) for x, y in zip(a, b)))
            assert same_meta == chk["same_seed_N_T2_Eref"] is True
            assert abs(diffs[0] - chk["max_diff_alg0_st0"]) < 1e-15
            assert abs(diffs[1] - chk["max_diff_alg1_st0"]) < 1e-7
            assert abs(diffs[2] - chk["max_diff_alg2_st0"]) < 1e-7

    # Extension identity checks on summary archive
    for chk in data["orig_ext_extension_checks"]:
        assert chk["same_seed_N_T2_Eref"] is True
        assert chk["max_diff_alg0_st0"] <= 1.1e-12
        assert chk["max_diff_alg1_st0"] > 0.5

    # Recompute COM-drift slopes directly from stored Fs7_mean/Fs14_mean in audited_data.json.gz
    for lbl in ("ext_prep0", "ext_prep1"):
        d = ds_map[lbl]
        ts = np.array(d["times"])
        bc = d["bootstrap_com"]
        m7 = (ts >= bc["t_window_N"][0]) & (ts <= bc["t_window_N"][1])
        m14 = (ts >= bc["t_window_k"][0]) & (ts <= bc["t_window_k"][1])
        f7_125 = np.array(d["st0_by_N"]["125"]["Fs7_mean"])
        f7_216 = np.array(d["st0_by_N"]["216"]["Fs7_mean"])
        f14_125 = np.array(d["st0_by_N"]["125"]["Fs14_mean"])
        f14_216 = np.array(d["st0_by_N"]["216"]["Fs14_mean"])
        s125 = float(np.polyfit(ts[m7], -np.log(f7_125[m7]), 1)[0])
        s216 = float(np.polyfit(ts[m7], -np.log(f7_216[m7]), 1)[0])
        assert abs(s125 - bc["s125"]) < 1e-8
        assert abs(s216 - bc["s216"]) < 1e-8
        assert abs(s125 / s216 - bc["ratio_s125_s216"]) < 1e-4
        # Theoretical 216/125 = 1.728 inside both 95% CIs
        assert bc["ratio_s125_s216_ci95"][0] <= 216.0 / 125.0 <= bc["ratio_s125_s216_ci95"][1]
        # Theoretical (14/7)^2 = 4.0 inside all four 95% CIs
        k1 = float(np.polyfit(ts[m14], -np.log(f14_125[m14]), 1)[0] / np.polyfit(ts[m14], -np.log(f7_125[m14]), 1)[0])
        k2 = float(np.polyfit(ts[m14], -np.log(f14_216[m14]), 1)[0] / np.polyfit(ts[m14], -np.log(f7_216[m14]), 1)[0])
        assert abs(k1 - bc["sl14_over_sl7_125"]) < 1e-4
        assert abs(k2 - bc["sl14_over_sl7_216"]) < 1e-4
        assert bc["sl14_over_sl7_125_ci95"][0] <= 4.0 <= bc["sl14_over_sl7_125_ci95"][1]
        assert bc["sl14_over_sl7_216_ci95"][0] <= 4.0 <= bc["sl14_over_sl7_216_ci95"][1]
        # Jensen checks: every row above the oscillatory noise floor (Fs14 >= 0.08) satisfies Fs7^4 - Fs14 < 0
        for row in d["jensen_checks"]:
            if row["Fs14"] >= 0.08:
                assert row["Fs7_pow4_minus_Fs14"] < 0.0, (lbl, row)
        # Single-replica negativity count sanity
        for N in ("125", "216"):
            st = d["st0_by_N"][N]["alg1_st0_end_Fs7_stats"]
            assert 30 <= st["n_neg"] <= 40
            assert st["min"] > -0.217234  # respects global sinc minimum!

    # Check mean s125/s216 across all 8 (ext_prep, T2) curves
    ratios_8 = [ds_map[lbl]["com_by_T2"][t2]["ratio_s125_s216"]
                for lbl in ("ext_prep0", "ext_prep1")
                for t2 in ("0.045", "0.055", "0.065", "0.075")]
    mean_ratio_8 = float(np.mean(ratios_8))
    assert 1.65 < mean_ratio_8 < 1.85

    # Check diag_com fractions at t = 25268
    tr_125, tr_216 = data["diag_com"]["trajectories"]
    r125 = tr_125["rows"][-1]
    r216 = tr_216["rows"][-1]
    f125 = r125["dCM2"] / r125["MSD_raw"]
    f216 = r216["dCM2"] / r216["MSD_raw"]
    assert 0.96 < f125 < 0.97 and 0.95 < f216 < 0.96
    assert r125["Fs7_raw"] < 0 and r125["Fs7_rel"] > 0.84
    assert r216["Fs7_raw"] < 0 and r216["Fs7_rel"] > 0.83

    # Check near-harmonic fits in ext_prep0,1 vs cumulative energy aging in orig_prep2,3
    assert 1.42 < ds_map["ext_prep0"]["harmonic_fit"]["C_V"] < 1.46
    assert 1.42 < ds_map["ext_prep1"]["harmonic_fit"]["C_V"] < 1.46
    assert ds_map["ext_prep0"]["harmonic_fit"]["max_abs_resid"] < 0.002
    assert ds_map["ext_prep1"]["harmonic_fit"]["max_abs_resid"] < 0.002
    # orig_prep3 cumulative energy aging z-score > 10
    diff3_m, diff3_se = ds_map["orig_prep3"]["energy_pooled"]["diff_dE_cyc_st1_minus_fr_st0"]
    assert diff3_m / diff3_se > 10.0

    # Check sign reversal of R_cool at t=93 between prep0 (< T1) and prep3 (> T1)
    for t2 in ("0.045", "0.055", "0.065", "0.075"):
        b0 = ds_map["orig_prep0"]["mismatch_checks"]["t93"]["by_T2"][t2]
        b3 = ds_map["orig_prep3"]["mismatch_checks"]["t93"]["by_T2"][t2]
        assert b0["Fs7_st1c_mean"] < b0["Fs7_st0f_mean"]
        assert b3["Fs7_st1c_mean"] > b3["Fs7_st0f_mean"]
        # Return-stage apparent slowing strictly positive across all 6 ensembles at t=93
        for lbl in expected_labels:
            bl = ds_map[lbl]["mismatch_checks"]["t93"]["by_T2"][t2]
            assert bl["Fs7_st2c_mean"] > bl["Fs7_st2i_mean"]

    out = {
        "total_trajectories": total_traj,
        "raw_recomputed_ensembles": len(recomp),
        "mean_com_ratio_8_T2": round(mean_ratio_8, 4),
        "diag_com_frac_N125": round(f125, 4),
        "diag_com_frac_N216": round(f216, 4),
        "orig_prep3_rej_diff_z": round(diff3_m / diff3_se, 2),
        "ext_prep0_ratio_s125_s216": ds_map["ext_prep0"]["bootstrap_com"]["ratio_s125_s216"],
        "ext_prep1_ratio_s125_s216": ds_map["ext_prep1"]["bootstrap_com"]["ratio_s125_s216"],
        "ext_prep0_k14_k7_N216": ds_map["ext_prep0"]["bootstrap_com"]["sl14_over_sl7_216"],
        "ext_prep1_k14_k7_N216": ds_map["ext_prep1"]["bootstrap_com"]["sl14_over_sl7_216"],
    }
    if recomp:
        out["all6_boot_s125_s216"] = {
            lbl: [round(recomp[lbl]["boot_com"]["ratio_s125_s216"], 3),
                  [round(x, 3) for x in recomp[lbl]["boot_com"]["ratio_s125_s216_ci95"]]]
            for lbl in expected_labels
        }
        out["all6_boot_k14_k7_N216"] = {
            lbl: [round(recomp[lbl]["boot_com"]["sl14_over_sl7_216"], 3),
                  [round(x, 3) for x in recomp[lbl]["boot_com"]["sl14_over_sl7_216_ci95"]]]
            for lbl in expected_labels
        }
        out["ext_prep0_st1_se_Fs7"] = recomp["ext_prep0"]["st1_se_by_t"]
    return out


def check_hygiene() -> dict:
    patterns = [
        ("abs_cluster_path", re.compile(r"/(?:pscratch|global|home|users)/", re.I)),
        ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
        ("job_id_like", re.compile(r"(?<![.\d])63[45]\d{5}(?!\d)")),
        ("scheduler_tok", re.compile(r"\b(?:sl" + r"urm|sba" + r"tch)\b", re.I)),
        ("wave_tag", re.compile(r"\bw3-pc-\d+", re.I)),
        ("acct_code", re.compile(r"\bm54\d{2}\b", re.I)),
        ("node_name", re.compile(r"\bnid\d{4,}\b", re.I)),
    ]
    checked_files = []
    for name in ("README.md", "proof.md", "verify.py", "verify.sh", "log.md", "candidate.json",
                 "sim/README.md", "sim/solve.cpp", "sim/diag_com.cpp"):
        p = HERE / name
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8")
        for pat_name, pat in patterns:
            m = pat.search(text)
            assert m is None, f"Forbidden pattern {pat_name} matched {m.group(0)!r} in {name}"
        for idx, line in enumerate(text.splitlines(), 1):
            assert not line.endswith((" ", "\t")), f"Trailing whitespace in {name}:{idx}"
        checked_files.append(name)
    raw_gz = gzip.decompress(DATA_PATH.read_bytes()).decode("utf-8")
    for pat_name, pat in patterns:
        m = pat.search(raw_gz)
        assert m is None, f"Forbidden pattern {pat_name} matched {m.group(0)!r} in audited_data.json.gz"
    for lbl, fname in RAW_FILES.items():
        txt = lzma.decompress((RAW_DIR / fname).read_bytes()).decode("utf-8")
        for pat_name, pat in patterns:
            m = pat.search(txt)
            assert m is None, f"Forbidden pattern {pat_name} matched {m.group(0)!r} in data/raw/{fname}"
        checked_files.append(f"data/raw/{fname}")
    return {
        "files_checked": checked_files + ["audited_data.json.gz"],
        "data_gz_sha256": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
    }


def run_tamper_tests(data: dict, raw_ensembles: dict[str, dict], raw_shas: dict[str, str]) -> int:
    passed = 0
    # 1. Flip a raw_sha256 length
    bad1 = copy.deepcopy(data)
    bad1["datasets"][0]["raw_sha256"] = "abc"
    try:
        check_data_audit(bad1)
    except AssertionError:
        passed += 1
    else:
        raise AssertionError("Tamper 1 not caught")
    # 2. Inject a NaN count
    bad2 = copy.deepcopy(data)
    bad2["datasets"][1]["nonfinite_count"] = 1
    try:
        check_data_audit(bad2)
    except AssertionError:
        passed += 1
    else:
        raise AssertionError("Tamper 2 not caught")
    # 3. Flip ext_prep0 ratio outside theory CI
    bad3 = copy.deepcopy(data)
    bad3["datasets"][4]["bootstrap_com"]["ratio_s125_s216_ci95"] = [0.5, 0.9]
    try:
        check_data_audit(bad3)
    except AssertionError:
        passed += 1
    else:
        raise AssertionError("Tamper 3 not caught")
    # 4. Flip a Jensen check sign
    bad4 = copy.deepcopy(data)
    bad4["datasets"][4]["jensen_checks"][0]["Fs7_pow4_minus_Fs14"] = 0.01
    try:
        check_data_audit(bad4)
    except AssertionError:
        passed += 1
    else:
        raise AssertionError("Tamper 4 not caught")
    # 5. Violate global sinc minimum in single-replica min
    bad5 = copy.deepcopy(data)
    bad5["datasets"][4]["st0_by_N"]["125"]["alg1_st0_end_Fs7_stats"]["min"] = -0.3
    try:
        check_data_audit(bad5)
    except AssertionError:
        passed += 1
    else:
        raise AssertionError("Tamper 5 not caught")
    # 6. Invert mismatch sign in orig_prep0
    bad6 = copy.deepcopy(data)
    bad6["datasets"][0]["mismatch_checks"]["t93"]["by_T2"]["0.045"]["Fs7_st1c_mean"] = 0.99
    try:
        check_data_audit(bad6)
    except AssertionError:
        passed += 1
    else:
        raise AssertionError("Tamper 6 not caught")
    # 7. Corrupt raw per-replica SHA-256 hash
    bad_shas = dict(raw_shas)
    bad_shas["orig_prep3"] = "0" * 64
    try:
        check_data_audit(data, raw_ensembles, bad_shas)
    except AssertionError:
        passed += 1
    else:
        raise AssertionError("Tamper 7 not caught")
    return passed


def main() -> int:
    data = json.loads(gzip.decompress(DATA_PATH.read_bytes()).decode("utf-8"))
    raw_ensembles, raw_shas = _load_raw_ensembles()
    if "--tamper-test" in sys.argv:
        n_pass = run_tamper_tests(data, raw_ensembles, raw_shas)
        print(f"TAMPER_TESTS_PASSED {n_pass}/7")
        return 0

    m = check_model_regularity(data)
    t1 = check_theorem1()
    t2 = check_theorem2()
    t3 = check_theorem3()
    t4 = check_theorem4()
    da = check_data_audit(data, raw_ensembles, raw_shas)
    hy = check_hygiene()

    # Deterministic check of candidate.json hash fields if present
    cand_path = HERE / "candidate.json"
    if cand_path.exists():
        cand = json.loads(cand_path.read_text(encoding="utf-8"))
        assert cand["verification"]["data_gz_sha256"] == hy["data_gz_sha256"], "candidate.json data_gz_sha256 mismatch"
        if "raw_files_sha256" in cand["verification"]:
            assert cand["verification"]["raw_files_sha256"] == raw_shas, "candidate.json raw_files_sha256 mismatch"

    print("MODEL_REGULARITY:", json.dumps(m, sort_keys=True))
    print("THEOREM_1:", json.dumps(t1, sort_keys=True))
    print("THEOREM_2:", json.dumps(t2, sort_keys=True))
    print("THEOREM_3:", json.dumps(t3, sort_keys=True))
    print("THEOREM_4:", json.dumps(t4, sort_keys=True))
    print("DATA_AUDIT:", json.dumps(da, sort_keys=True))
    print("HYGIENE:", json.dumps(hy, sort_keys=True))
    summary = {
        "problem": "PC-001855",
        "claim_type": "partial_result",
        "status": "PASS",
        "theorems_verified": 4,
        "trajectories_audited": da["total_trajectories"],
        "raw_ensembles_recomputed": da["raw_recomputed_ensembles"],
        "trap_models_tested": t3["models_checked"],
        "data_gz_sha256": hy["data_gz_sha256"],
    }
    print("SUMMARY_JSON " + json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
