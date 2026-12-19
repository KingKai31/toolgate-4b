"""Statistics for the clarify/call/refuse evaluation. Pure stdlib.

Everything here is deliberately elementary and hand-checkable: no scipy, no
simulation, no hidden continuity corrections.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence, Tuple

# --------------------------------------------------------------- normal dist

_SQRT2 = math.sqrt(2.0)


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / _SQRT2))


def norm_ppf(p: float) -> float:
    """Inverse standard normal CDF. Acklam's algorithm + one Halley refinement.

    Accurate to ~1e-15, which is far more than we need; used so that z-values
    are computed rather than hard-coded.
    """
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0,1)")
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        x = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    elif p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    else:
        q = p - 0.5
        r = q * q
        x = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
            (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
    e = norm_cdf(x) - p
    u = e * math.sqrt(2 * math.pi) * math.exp(x * x / 2)
    return x - u / (1 + x * u / 2)


def z_for(alpha: float, two_sided: bool = True) -> float:
    return norm_ppf(1 - alpha / 2) if two_sided else norm_ppf(1 - alpha)


# --------------------------------------------------------------- REQ 4: Wilson


@dataclass
class Rate:
    k: int
    n: int
    point: Optional[float]
    lo: Optional[float]
    hi: Optional[float]
    alpha: float

    def to_dict(self) -> Dict:
        return asdict(self)


def wilson(k: int, n: int, alpha: float = 0.05) -> Rate:
    """Wilson score interval for a binomial proportion (no continuity correction).

    Checks: wilson(50,100) -> (0.40383, 0.59617); wilson(0,10) -> (0, 0.27753).
    """
    if n <= 0:
        return Rate(k, n, None, None, None, alpha)
    if k < 0 or k > n:
        raise ValueError("k must satisfy 0 <= k <= n")
    z = z_for(alpha)
    p = k / n
    z2 = z * z
    denom = n + z2
    centre = (k + z2 / 2.0) / denom
    half = (z / denom) * math.sqrt(k * (n - k) / n + z2 / 4.0)
    lo, hi = centre - half, centre + half
    if abs(lo) < 1e-12:
        lo = 0.0
    if abs(hi - 1.0) < 1e-12:
        hi = 1.0
    return Rate(k, n, p, max(0.0, lo), min(1.0, hi), alpha)


# --------------------------------------------------- REQ 3: McNemar mid-p test


def _binom_pmf(n: int, i: int, p: float = 0.5) -> float:
    return math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i))


@dataclass
class McNemar:
    b: int
    c: int
    n_discordant: int
    p_exact: Optional[float]
    p_midp: Optional[float]
    odds_ratio: Optional[float]

    def to_dict(self) -> Dict:
        return asdict(self)


def mcnemar_midp(b: int, c: int) -> McNemar:
    """Two-sided McNemar mid-p test on discordant pairs.

    b = pairs where A correct and B wrong; c = pairs where B correct and A wrong.
    mid-p = exact two-sided p MINUS the point mass at the observed count.
    NOT continuity-corrected, and NOT the exact conditional test (which is
    conservative at the small discordant counts typical of these evals).

    Hand check: b=10, c=3  ->  exact = 2*378/8192 = 0.09228516,
                               pmf(3) = 286/8192 = 0.03491211,
                               mid-p  = 0.05737305.
    """
    if b < 0 or c < 0:
        raise ValueError("b, c must be non-negative")
    n = b + c
    if n == 0:
        return McNemar(b, c, 0, None, None, None)
    k = min(b, c)
    tail = sum(_binom_pmf(n, i) for i in range(k + 1))
    p_exact = min(1.0, 2.0 * tail)
    p_midp = min(1.0, max(0.0, 2.0 * tail - _binom_pmf(n, k)))
    orat = (b / c) if c > 0 else None
    return McNemar(b, c, n, p_exact, p_midp, orat)


def discordant_counts(a: Sequence[int], b: Sequence[int]) -> Tuple[int, int, int, int]:
    """Return (n11, b, c, n00) for two paired 0/1 outcome vectors."""
    if len(a) != len(b):
        raise ValueError("paired vectors must have equal length")
    n11 = sum(1 for x, y in zip(a, b) if x and y)
    nb = sum(1 for x, y in zip(a, b) if x and not y)
    nc = sum(1 for x, y in zip(a, b) if y and not x)
    n00 = sum(1 for x, y in zip(a, b) if not x and not y)
    return n11, nb, nc, n00


def paired_rho(a: Sequence[int], b: Sequence[int]) -> Optional[float]:
    """Pearson correlation of two paired 0/1 vectors (phi coefficient)."""
    n = len(a)
    if n == 0:
        return None
    pa, pb = sum(a) / n, sum(b) / n
    va, vb = pa * (1 - pa), pb * (1 - pb)
    if va <= 0 or vb <= 0:
        return None
    cov = sum((x - pa) * (y - pb) for x, y in zip(a, b)) / n
    return cov / math.sqrt(va * vb)


# ------------------------------------------------- REQ 5: resolution ratio


@dataclass
class Resolution:
    n: int
    p_a: float
    p_b: float
    rho: float
    delta_observed: float
    sigma_d2: float
    n_star: Optional[float]
    q: Optional[float]
    mde: Optional[float]
    resolved: Optional[bool]
    alpha: float
    power: float
    z_sum_sq: float

    def to_dict(self) -> Dict:
        return asdict(self)


Z_SUM_SQ_95_80 = 7.849  # (z_{0.975} + z_{0.80})^2 = (1.96 + 0.8416)^2


def resolution_ratio(p_a: float, p_b: float, n: int, rho: float = 0.0,
                     delta: Optional[float] = None, alpha: float = 0.05,
                     power: float = 0.80) -> Resolution:
    """Is the test set big enough to resolve the observed effect?

        sigma_D^2 = p_A q_A + p_B q_B - 2 rho sqrt(p_A q_A p_B q_B)
        N*        = (z_{1-a/2} + z_{1-b})^2 * sigma_D^2 / delta^2
        q         = N / N*          (q >= 1 means adequately powered)
        MDE       = sqrt(z_sum_sq * sigma_D^2 / N)

    delta defaults to the observed |p_A - p_B|.
    """
    for p in (p_a, p_b):
        if not 0.0 <= p <= 1.0:
            raise ValueError("proportions must lie in [0,1]")
    if not -1.0 <= rho <= 1.0:
        raise ValueError("rho must lie in [-1,1]")
    qa, qb = p_a * (1 - p_a), p_b * (1 - p_b)
    sigma_d2 = qa + qb - 2.0 * rho * math.sqrt(max(0.0, qa * qb))
    sigma_d2 = max(0.0, sigma_d2)

    if abs(alpha - 0.05) < 1e-12 and abs(power - 0.80) < 1e-12:
        zsum2 = Z_SUM_SQ_95_80
    else:
        zsum2 = (z_for(alpha) + norm_ppf(power)) ** 2

    d_obs = abs(p_a - p_b)
    d = d_obs if delta is None else abs(delta)

    n_star = (zsum2 * sigma_d2 / (d * d)) if d > 0 and sigma_d2 > 0 else None
    if sigma_d2 == 0.0 and d > 0:
        n_star = 0.0
    q = (n / n_star) if n_star not in (None, 0.0) else (float("inf") if n_star == 0.0 else None)
    mde = math.sqrt(zsum2 * sigma_d2 / n) if n > 0 else None
    resolved = (q is not None and q >= 1.0)
    return Resolution(n, p_a, p_b, rho, d_obs, sigma_d2, n_star, q, mde, resolved,
                      alpha, power, zsum2)


# ------------------------------- REQ 6: Hoeffding non-inferiority gate


@dataclass
class NonInferiority:
    d_hat: float
    n: int
    epsilon: float
    alpha: float
    width: float
    slack: float
    lower_bound: Optional[float]
    passes: Optional[bool]

    def to_dict(self) -> Dict:
        return asdict(self)


def hoeffding_noninferiority(d_hat: float, n: int, epsilon: float,
                             alpha: float = 0.05, w: float = 2.0) -> NonInferiority:
    """One-sided distribution-free gate on the mean paired difference.

        L = d_hat - W * sqrt(log(1/alpha) / (2n)),   W = range of the per-item
                                                     difference (2 for [0,1] scores)
        PASS iff L >= -epsilon.

    This is an assumption-free lower confidence bound, so it does not degrade
    into "we failed to detect harm, therefore ship". epsilon must be declared
    before looking at the data.
    """
    if n <= 0:
        return NonInferiority(d_hat, n, epsilon, alpha, float("inf"), float("inf"), None, None)
    if epsilon < 0:
        raise ValueError("epsilon (margin) must be non-negative")
    slack = math.sqrt(math.log(1.0 / alpha) / (2.0 * n))
    width = w * slack
    lower = d_hat - width
    return NonInferiority(d_hat, n, epsilon, alpha, width, slack, lower, lower >= -epsilon)


def required_n_hoeffding(epsilon: float, d_hat: float = 0.0, alpha: float = 0.05,
                         w: float = 2.0) -> Optional[int]:
    """Smallest n for which the gate could pass at this observed d_hat."""
    room = epsilon + d_hat
    if room <= 0:
        return None
    return int(math.ceil(math.log(1.0 / alpha) / (2.0 * (room / w) ** 2)))


# ------------------------------- REQ 1: twin-pair balanced accuracy


@dataclass
class TwinScore:
    n_pairs: int
    n_present: int
    n_missing: int
    acc_present: Rate
    acc_missing: Rate
    balanced_accuracy: Optional[float]
    balanced_accuracy_lo: Optional[float]
    balanced_accuracy_hi: Optional[float]
    pair_strict: Rate          # both halves of the pair correct
    per_pair_strict: List[int]

    def to_dict(self) -> Dict:
        d = asdict(self)
        return d


def twin_pair_balanced_accuracy(pairs: Sequence[Dict], alpha: float = 0.05) -> TwinScore:
    """pairs: [{"pair_id":..., "present_correct":0/1, "missing_correct":0/1}, ...]

    balanced_accuracy = 0.5*(acc on gold=call half + acc on gold=clarify half).
    A degenerate always-call model scores 0.5*(1+0) = 0.50; always-clarify
    scores 0.5*(0+1) = 0.50. pair_strict (BOTH halves right) is reported
    alongside and is what the McNemar test is run on.
    """
    pres = [int(bool(p["present_correct"])) for p in pairs]
    miss = [int(bool(p["missing_correct"])) for p in pairs]
    strict = [int(a and b) for a, b in zip(pres, miss)]
    rp = wilson(sum(pres), len(pres), alpha)
    rm = wilson(sum(miss), len(miss), alpha)
    bal = lo = hi = None
    if rp.point is not None and rm.point is not None:
        bal = 0.5 * (rp.point + rm.point)
        # Interval on the mean of two independent arm proportions, normal approx
        z = z_for(alpha)
        var = 0.0
        for r in (rp, rm):
            var += 0.25 * (r.point * (1 - r.point) / r.n if r.n else 0.0)
        half = z * math.sqrt(var)
        lo, hi = max(0.0, bal - half), min(1.0, bal + half)
    return TwinScore(len(pairs), len(pres), len(miss), rp, rm, bal, lo, hi,
                     wilson(sum(strict), len(strict), alpha), strict)


__all__ = [
    "norm_cdf", "norm_ppf", "z_for", "Rate", "wilson",
    "McNemar", "mcnemar_midp", "discordant_counts", "paired_rho",
    "Resolution", "resolution_ratio", "Z_SUM_SQ_95_80",
    "NonInferiority", "hoeffding_noninferiority", "required_n_hoeffding",
    "TwinScore", "twin_pair_balanced_accuracy",
]
