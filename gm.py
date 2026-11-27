# -*- coding: utf-8 -*-
"""General-M audit engine (any number of creator groups, M <= 16).

Same estimator, contract and verdict logic as lean_audit.py, written for
arbitrary M with streaming accumulators so that M = 16 (65,536 coalitions)
fits in memory: per-user coalition tables are never stored; the direct
Shapley statistic Phi_u^i is accumulated coalition by coalition.

Used by granularity.py (real data, M in {4, 6, 8, 12, 16}) and synthetic.py
(semi-synthetic ground truth).
"""
import math, os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import coval_lib as cv
import contract
from contract import corrected, PairedExcess, paired_verdicts

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "KuaiRand-Pure", "data")


def percfg(M):
    """Family members per configuration, as in Table 2 of the paper."""
    return contract.percfg(M)


def masks_for(M):
    NC = 1 << M
    return ((np.arange(NC)[:, None] >> np.arange(M)[None, :]) & 1).astype(bool)


def shapley_weights(M):
    f = [math.factorial(k) for k in range(M + 1)]
    return np.array([f[k] * f[M - k - 1] / f[M] for k in range(M)])


def ebv(s1, s2, n, rng_b, L):
    var = np.maximum(0.0, (s2 - s1 * s1 / n) / (n - 1))
    return np.sqrt(2 * var * L / n) + 7 * rng_b * L / (3 * (n - 1))


def exposure_groups(M, std_video, v2a, authors):
    """M equal-count bins of authors ranked by production impressions."""
    expo = std_video.map(v2a).dropna().astype(np.int64).value_counts()
    expo = expo.reindex(authors).fillna(0).to_numpy()
    order = np.argsort(expo, kind="stable")
    g = np.empty(len(order), dtype=int)
    for q in range(M):
        g[order[q * len(order) // M:(q + 1) * len(order) // M]] = q
    return pd.DataFrame({"author_id": authors, "group": g})


def fit_models(std, Xp, tr, M):
    """One weighted logistic per group on aggregated (profile, label) counts."""
    npf = Xp.shape[0]
    Q = np.zeros((npf, M), dtype=np.float32)
    prior = []
    for g in range(M):
        sel = tr & (std["g"] == g)
        p, y = std["prof"][sel], std["r"][sel]
        tot = len(p); pos = float(y.sum())
        prior.append((pos, tot))
        if tot < 50 or pos == 0 or pos == tot:
            Q[:, g] = pos / max(tot, 1)
            continue
        c1 = np.bincount(p, weights=y, minlength=npf)
        c0 = np.bincount(p, minlength=npf) - c1
        X = np.vstack([Xp, Xp]); yy = np.r_[np.ones(npf), np.zeros(npf)]
        w = np.r_[c1, c0]; nz = w > 0
        clf = LogisticRegression(max_iter=300)
        clf.fit(X[nz], yy[nz], sample_weight=w[nz])
        Q[:, g] = clf.predict_proba(Xp)[:, 1]
    return Q, prior


def serving(Q, prior, mk, beta):
    """Coalition-mean deviation prior, softmax at temperature beta."""
    Cl = np.where(mk)[0]
    sc = sum(prior[g][0] for g in Cl); nn = sum(prior[g][1] for g in Cl)
    mu = np.float32(sc / nn if nn > 0 else 0.0)
    S = np.full(Q.shape, mu, dtype=np.float32)
    if len(Cl):
        S[:, Cl] = Q[:, Cl]
    S = S / np.float32(beta)
    S -= S.max(axis=1, keepdims=True)
    np.exp(S, out=S)
    S /= S.sum(axis=1, keepdims=True)
    return S


def eval_fold(Q, prior, beta, M, g, r, pr, uinv, Uu, p0, rho, L, share, unit="user"):
    """Audit one evaluation fold. Returns corrected coalition statistics, direct
    Shapley values for the creator game, and paired payout excesses.

    unit="user": user-cluster contract (the paper's); unit="imp": impressions
    treated as independent (for comparison only)."""
    NC = 1 << M
    mks = masks_for(M)
    coef = shapley_weights(M)
    W = float(1.0 / p0.min())
    Nu = np.maximum(np.bincount(uinv, minlength=Uu).astype(np.float64), 1.0)
    W0 = (1.0 / p0)[g].astype(np.float32)
    combo = uinv.astype(np.int64) * M + g
    n = len(g)
    N = Uu if unit == "user" else n
    vC = np.zeros(NC); eC = np.zeros(NC); vP = np.zeros(NC); eP = np.zeros(NC)
    Uper = np.zeros((NC, M)); Eper = np.zeros((NC, M))
    Phi = np.zeros((M, N))
    pex = PairedExcess(NC, M, share)
    onehot = None
    for c in [NC - 1] + list(range(NC - 1)):          # grand coalition first
        mk = mks[c]; k = int(mk.sum())
        S = serving(Q, prior, mk, beta)
        z = (S[pr, g] * W0 * r).astype(np.float64)
        if unit == "user":
            cell = np.bincount(combo, weights=z, minlength=Uu * M).reshape(Uu, M) / Nu[:, None]
            Tp = cell.sum(axis=1)
            Tc = cell[:, mk].sum(axis=1) if k else np.zeros(Uu)
            Uper[c] = cell.mean(axis=0)
            Eper[c] = ebv(cell.sum(axis=0), (cell * cell).sum(axis=0), Uu, W, L)
            if c == NC - 1:
                TG = Tc.copy(); cellG = cell.copy()
            pex.add(c, mk.astype(float), Tc, TG, cellG[:, mk].sum(axis=1), W)
        else:
            if onehot is None:
                onehot = np.zeros((n, M), bool); onehot[np.arange(n), g] = True
            Tp = z
            Tc = z * mk[g]
            zs = z[:, None] * onehot
            Uper[c] = zs.mean(axis=0)
            Eper[c] = ebv(zs.sum(axis=0), (zs * zs).sum(axis=0), n, W, L)
            if c == NC - 1:
                TG = Tc.copy()
            pex.add(c, mk.astype(float), Tc, TG, TG * mk[g], W)
        vP[c] = Tp.mean(); eP[c] = ebv(Tp.sum(), (Tp * Tp).sum(), N, W, L)
        vC[c] = Tc.mean(); eC[c] = ebv(Tc.sum(), (Tc * Tc).sum(), N, W, L)
        if k:
            Phi[mk] += coef[k - 1] * Tc
        if k < M:
            Phi[~mk] -= coef[k] * Tc
    eC = corrected(eC, vC, rho); eP = corrected(eP, vP, rho)
    Eper = corrected(Eper, Uper, rho)
    up = vC + eC
    ph = Phi.mean(axis=1)
    pe = np.zeros(M)
    for i in range(M):
        wo = np.where(~mks[:, i])[0]; wi = wo | (1 << i)
        bias = rho * float(coef[mks[wo].sum(axis=1)] @ (up[wi] + up[wo]))
        pe[i] = float(ebv(Phi[i].sum(), (Phi[i] ** 2).sum(), N, 2 * W, L)) + bias
    Dh, eD = pex.finish(L, rho, up, Uper[-1] + Eper[-1], mks)
    return dict(vC=vC, eC=eC, vP=vP, eP=eP, Uper=Uper, Eper=Eper,
                phi=ph, eps_phi=pe, W=W, rho=rho, Dh=Dh, eD=eD)


def summarise(F, share, M):
    """Verdicts, least core, monotonicity and head/tail shares from fold-averaged F."""
    NC = 1 << M
    mks = masks_for(M).astype(float)
    vC, eC, Uper, Eper = F["vC"], F["eC"], F["Uper"], F["Eper"]
    V = cv.verdicts(vC, eC, share * vC[-1], share * eC[-1], mks)
    st = V.state.to_numpy()[1:]                       # drop the empty coalition
    pe_eng = paired_verdicts(F["Dh"][0], F["eD"][0])
    pe_th = paired_verdicts(F["Dh"][1], F["eD"][1])
    lc, _ = cv.least_core(vC, mks)
    # per-member monotonicity: u_a(C+i) >= u_a(C) for a in C, i not in C
    viol = tests = 0
    mb = masks_for(M)
    for i in range(M):
        C = np.where(~mb[:, i])[0]; Cj = C | (1 << i)
        D = Uper[Cj] - Uper[C]; B = Eper[Cj] + Eper[C]
        mem = mb[C]
        tests += int(mem.sum()); viol += int(((D < -B) & mem).sum())
    g_ = vC[-1]; ev = eC[-1]
    phi, ep = F["phi"], F["eps_phi"]
    up = (phi + ep) / max(g_ - ev, 1e-9)
    lo = np.maximum((phi - ep) / (g_ + ev), 0.0)
    pst = np.array(pe_eng["states"])
    return dict(M=M, coalitions=NC - 1,
                paired_blocked=pe_eng["blocked"], paired_stable=pe_eng["stable"],
                paired_blocked_frac=float((pst == "BLOCKED").mean()),
                paired_decisive_frac=float((pst != "undecidable").mean()),
                theory_blocked=pe_th["blocked"], theory_stable=pe_th["stable"],
                blocked=int((st == "BLOCKED").sum()), stable=int((st == "stable").sum()),
                undecidable=int((st == "undecidable").sum()),
                blocked_frac=float((st == "BLOCKED").mean()),
                decisive_frac=float((st != "undecidable").mean()),
                least_core=float(lc), lc_halfwidth=float(2 * eC.max()),
                core_empty_certified=bool(lc - 2 * eC.max() > 0),
                median_eps=float(np.median(eC[1:])),
                median_rel_eps=float(np.median(eC[1:] / np.maximum(vC[1:], 1e-12))),
                mono_tests=tests, mono_viol=viol,
                mono_viol_frac=float(viol / max(tests, 1)),
                head_paid=float(share[-1]), head_phi=float(phi[-1] / g_),
                head_upper=float(up[-1]),
                head_overpaid=bool(share[-1] > up[-1]),
                tail_paid=float(share[0]), tail_phi=float(phi[0] / g_),
                tail_lower=float(lo[0]),
                tail_underpaid=bool(share[0] < lo[0]),
                shares_phi=[float(x / g_) for x in phi],
                shares_paid=[float(x) for x in share],
                v_grand=float(g_), W=float(F["W"]), rho=float(F["rho"]))
