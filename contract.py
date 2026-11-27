# -*- coding: utf-8 -*-
"""Cross-fitted propensities and the certified propensity term.

Why this exists. If the group shares that normalise the weights are computed on
the same users whose scores are then averaged, every user's score T_u shares a
random denominator, so the T_u are not independent and the empirical-Bernstein
bound does not apply as stated. We therefore estimate the shares on the OTHER
fold's randomized impressions. Conditional on that fold the weights are
constants and the evaluation users' T_u are i.i.d., so the bound applies to
them directly.

The price is that the estimated share p_hat differs from the true assignment
probability p. The randomized slice assigns a group to each impression
independently of everything else, so the group indicators are i.i.d.
Bernoulli(p_g) and p_hat is certified by the same empirical-Bernstein bound.
With rho = max_g |p_g / p_hat_g - 1| certified, and every coalition value a
non-negative combination of per-group terms, the mean of T_u lies in
[(1-rho) v, (1+rho) v]. Inverting gives the corrected half-width

    eps' = (eps + rho * v_hat) / (1 - rho),

which is what every certificate in the paper now reports.
"""
import math
import numpy as np


def eb_halfwidth(s1, s2, n, rng_b, L):
    """Two-sided empirical-Bernstein half-width (Maurer-Pontil) from moments."""
    var = max(0.0, (s2 - s1 * s1 / n) / (n - 1))
    return math.sqrt(2 * var * L / n) + 7 * rng_b * L / (3 * (n - 1))


def fold_shares(g_all, user_all, eval_parity, M, L):
    """Group shares from the users NOT in the evaluation fold, plus rho.

    Returns (p_hat, rho, W) where W = 1/min p_hat bounds the weights.
    """
    sel = (user_all % 2) != eval_parity
    g = g_all[sel]
    n = len(g)
    cnt = np.bincount(g, minlength=M).astype(np.float64)
    p = cnt / n
    rho = 0.0
    for k in range(M):
        e = eb_halfwidth(cnt[k], cnt[k], n, 1.0, L)      # indicator: s2 == s1
        rho = max(rho, e / p[k])
    return p, float(rho), float(1.0 / p.min())


def corrected(eps, v_hat, rho):
    """Fold the certified propensity term into a half-width."""
    return (eps + rho * abs(v_hat)) / (1.0 - rho)


def percfg(M):
    """Declared family members per configuration (Table 2 of the paper).

    3 * 2^M coalition values (three games), M payout values, M group shares,
    2M direct Shapley certificates, M * 2^M per-member values, and 2 * 2^M
    paired payout excesses (one per coalition for each of the two payouts).
    """
    NC = 1 << M
    return 3 * NC + M + M + 2 * M + M * NC + 2 * NC


class PairedExcess:
    """Paired certificates for a coalition's excess over a payout.

    For coalition C the creator game's excess over a payout theta is
    v(C) - theta(C). Both terms are means over the same evaluation users, so
    the per-user difference D_u(C) is itself an i.i.d. mean and is certified
    once, instead of adding the two half-widths:

      engagement payout   D_u(C) = T_u(C) - S_C * T_u([M]),   S_C = sum_{a in C} s_a / sum s
      theory payout       D_u(C) = T_u(C) - sum_{a in C} T_u^a([M])

    where T_u^a([M]) is user u's per-member value under the grand policy.
    Ranges: [-S_C W, W] and [-W, W]. The propensity term is added afterwards
    with the certified upper ends (see bias()).
    """

    def __init__(self, NC, M, share):
        self.NC, self.M = NC, M
        self.share = np.asarray(share, float)
        self.s1 = np.zeros((2, NC)); self.s2 = np.zeros((2, NC)); self.n = None
        self.rng = np.zeros((2, NC))

    def add(self, c, mask, Tc, TG, cellG_C, W):
        """Tc, TG: per-unit creator-game values of C and of [M]; cellG_C: per-unit
        sum over a in C of the grand policy's member values (all same length)."""
        S = float(mask @ self.share)
        for k, D, rb in ((0, Tc - S * TG, (1.0 + S) * W), (1, Tc - cellG_C, 2.0 * W)):
            self.s1[k, c] = D.sum(); self.s2[k, c] = (D * D).sum(); self.rng[k, c] = rb
        self.n = len(Tc)

    def finish(self, L, rho, upC, upU_grand, masks):
        """Return (Dhat, eps) arrays of shape (2, NC) with the propensity term."""
        n = self.n
        Dhat = self.s1 / n
        e0 = np.array([[eb_halfwidth(self.s1[k, c], self.s2[k, c], n, self.rng[k, c], L)
                        if c else 0.0 for c in range(self.NC)] for k in range(2)])
        S = masks.astype(float) @ self.share
        bias = np.vstack([rho * (upC + S * upC[-1]),
                          rho * (upC + masks.astype(float) @ upU_grand)])
        return Dhat, e0 + bias


def paired_verdicts(Dhat, eps):
    """Three-state verdicts over the non-empty coalitions from paired excesses."""
    d, e = Dhat[1:], eps[1:]
    st = np.where(d - e > 0, "BLOCKED", np.where(d + e <= 0, "stable", "undecidable"))
    return dict(blocked=int((st == "BLOCKED").sum()), stable=int((st == "stable").sum()),
                undecidable=int((st == "undecidable").sum()), max_LB=float((d - e).max()),
                states=st.tolist())
