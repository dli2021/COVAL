# -*- coding: utf-8 -*-
"""Pooled training map: one shared model per coalition, refit on the union of
the coalition's data.

The separable map of lean_audit.py fits one model per group on that group's own
data, once, and coalition membership only changes which scores enter the softmax.
That map has no data complementarity: all non-additivity comes from softmax
renormalisation over a fixed exposure budget.

Here T(D_C) fits ONE logistic on the union of the coalition's impressions, with
shared user-profile coefficients and group intercepts, so a group's data sharpens
the profile coefficients used to score every other member. Adding a group can
now make incumbents better off, which is what a data-sharing game means.

Usage: python lean_pooled.py <tag> [beta] [prior] [reward] [--nfam N]
  --nfam N  price the union bound over N reported configurations, not one.
"""
import os, sys, math, json, time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import coval_lib as cv
from lean_audit import load_lean, M, NC, DELTA, K, masks, OUT
from contract import fold_shares, corrected, percfg, PairedExcess, paired_verdicts

NFAM = int(os.environ.get("NFAM", "1"))
FAMILY = K * percfg(M) * NFAM
L = math.log(4.0 * FAMILY / DELTA)


def eb(s1, s2, n, rng_b):
    var = max(0.0, (s2 - s1 * s1 / n) / (n - 1))
    return math.sqrt(2 * var * L / n) + 7 * rng_b * L / (3 * (n - 1))


def build_counts(std, tr_mask, npf):
    """Aggregate training impressions to (profile, group) positive/total counts."""
    p, g, y = std["prof"][tr_mask], std["g"][tr_mask], std["r"][tr_mask]
    cellidx = p.astype(np.int64) * M + g
    c1 = np.bincount(cellidx, weights=y, minlength=npf * M)
    ct = np.bincount(cellidx, minlength=npf * M).astype(np.float64)
    return c1.reshape(npf, M), ct.reshape(npf, M)


def fit_pooled(Xp, c1, ct, Cl):
    """One logistic on the union of coalition data.

    Design matrix: profile indicators (shared across groups, so data from one
    group informs every other group's scores) plus group intercepts.
    Returns scores for all (profile, group) with g in Cl, and the pooled base rate.
    """
    npf, nfeat = Xp.shape
    pos = c1[:, Cl]; tot = ct[:, Cl]
    npos, ntot = float(pos.sum()), float(tot.sum())
    Q = np.zeros((npf, M), dtype=np.float32)
    base = npos / max(ntot, 1.0)
    if ntot < 50 or npos == 0 or npos == ntot:
        Q[:, Cl] = base
        return Q, npos, ntot
    # rows: (profile, group-in-C) x {y=1, y=0}
    G = len(Cl)
    Xprof = np.repeat(Xp, G, axis=0)                       # (npf*G, nfeat)
    Xg = np.zeros((npf * G, G), dtype=np.float32)
    Xg[np.arange(npf * G), np.tile(np.arange(G), npf)] = 1.0
    Xcell = np.hstack([Xprof, Xg])
    w1 = pos.reshape(-1); w0 = (tot - pos).reshape(-1)
    X = np.vstack([Xcell, Xcell])
    yy = np.r_[np.ones(npf * G), np.zeros(npf * G)]
    w = np.r_[w1, w0]
    nz = w > 0
    if nz.sum() < 2 or len(np.unique(yy[nz])) < 2:
        Q[:, Cl] = base
        return Q, npos, ntot
    clf = LogisticRegression(max_iter=300)
    clf.fit(X[nz], yy[nz], sample_weight=w[nz])
    pr = clf.predict_proba(Xcell)[:, 1].reshape(npf, G)
    Q[:, Cl] = pr.astype(np.float32)
    return Q, npos, ntot


def serving_pooled(Q, Cl, mu, beta):
    S = np.full(Q.shape, np.float32(mu), dtype=np.float32)
    if len(Cl):
        S[:, Cl] = Q[:, Cl]
    S = S / np.float32(beta)
    S -= S.max(axis=1, keepdims=True)
    np.exp(S, out=S)
    S /= S.sum(axis=1, keepdims=True)
    return S


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "pooled"
    beta = float(sys.argv[2]) if len(sys.argv) > 2 else 0.02
    prior_mode = sys.argv[3] if len(sys.argv) > 3 else "coalition_mean"
    reward = sys.argv[4] if len(sys.argv) > 4 else "is_click"
    t0 = time.time()
    std, rand, Xp = load_lean(reward)
    npf = Xp.shape[0]
    W = 0.0
    gpos = np.bincount(std["g"], weights=std["r"], minlength=M)
    gtot = np.bincount(std["g"], minlength=M).astype(float)
    globmu = float(gpos.sum() / gtot.sum())
    print(f"loaded {time.time()-t0:.0f}s profiles={npf} W={W:.2f} "
          f"L={L:.3f} nfam={NFAM}", flush=True)

    vol = np.bincount(std["g"], weights=std["r"], minlength=M)
    share = vol / vol.sum()
    accs = None; finfo = []; pdir = []; pacc = None
    for ef in (0, 1):
        tr = (std["user"] % 2) == (1 - ef)
        ev = (rand["user"] % 2) == ef
        p0, rho, W = fold_shares(rand["g"], rand["user"], ef, M, L)
        c1, ct = build_counts(std, tr, npf)
        g = rand["g"][ev]; r = rand["r"][ev]; pr_ = rand["prof"][ev]
        uid, uinv = np.unique(rand["user"][ev], return_inverse=True)
        Uu, n = len(uid), len(g)
        Nu = np.maximum(np.bincount(uinv, minlength=Uu).astype(np.float64), 1.0)
        W0 = (1.0 / p0)[g].astype(np.float32)
        combo = uinv.astype(np.int64) * M + g
        vC = np.zeros(NC); eC = np.zeros(NC); vP = np.zeros(NC); eP = np.zeros(NC)
        Uper = np.zeros((NC, M)); Eper = np.zeros((NC, M))
        Tall = np.zeros((NC, Uu))          # per-user creator-game values
        for c in range(NC):
            Cl = np.where(masks[c])[0]
            Q, npos, ntot = fit_pooled(Xp, c1, ct, Cl)
            mu = (npos / ntot) if (prior_mode == "coalition_mean" and ntot > 0) else globmu
            S = serving_pooled(Q, Cl, mu, beta)
            z = (S[pr_, g] * W0 * r).astype(np.float64)
            cell = np.bincount(combo, weights=z, minlength=Uu * M).reshape(Uu, M) / Nu[:, None]
            Tp = cell.sum(axis=1)
            vP[c] = Tp.mean(); eP[c] = eb(Tp.sum(), (Tp * Tp).sum(), Uu, W)
            Tc = cell[:, masks[c]].sum(axis=1) if masks[c].any() else np.zeros(Uu)
            Tall[c] = Tc
            vC[c] = Tc.mean(); eC[c] = eb(Tc.sum(), (Tc * Tc).sum(), Uu, W)
            Uper[c] = cell.mean(axis=0)
            Eper[c] = [eb(cell[:, a].sum(), (cell[:, a] ** 2).sum(), Uu, W)
                       for a in range(M)]
            if c == NC - 1:
                cellG = cell.copy()
            if c % 32 == 0:
                print(f"  fold {ef} coalition {c}/{NC} ({time.time()-t0:.0f}s)", flush=True)
        # direct per-user Shapley: phi_i is itself a mean over independent users
        fct = [math.factorial(k) for k in range(M + 1)]
        coef = np.array([fct[bin(c).count("1")] * fct[M - bin(c).count("1") - 1] / fct[M]
                         for c in range(NC)])
        # certified propensity term on every coalition-level half-width
        eC = np.array([corrected(e, v, rho) for e, v in zip(eC, vC)])
        eP = np.array([corrected(e, v, rho) for e, v in zip(eP, vP)])
        Eper = np.array([[corrected(e, v, rho) for e, v in zip(er, vr)]
                         for er, vr in zip(Eper, Uper)])
        up = vC + eC
        ph = np.zeros(M); pe = np.zeros(M)
        for i in range(M):
            wo = np.where(~masks[:, i])[0]; wi = wo | (1 << i)
            Phi = coef[wo] @ (Tall[wi] - Tall[wo])
            ph[i] = Phi.mean()
            var = float(np.var(Phi, ddof=1))
            pe[i] = (math.sqrt(2 * var * L / Uu) + 7 * (2 * W) * L / (3 * (Uu - 1))
                     + rho * float(coef[wo] @ (up[wi] + up[wo])))
        pdir.append((ph, pe, float(eC[NC - 1])))
        pex = PairedExcess(NC, M, share)
        for c in range(NC):
            pex.add(c, masks[c].astype(float), Tall[c], Tall[-1],
                    cellG[:, masks[c]].sum(axis=1), W)
        Dh, eD = pex.finish(L, rho, vC + eC, Uper[-1] + Eper[-1], masks)
        pacc = [Dh, eD] if pacc is None else [pacc[0] + Dh, pacc[1] + eD]
        finfo.append(dict(users=int(Uu), impressions=int(n), rho=rho, W=W))
        cur = [vC, eC, vP, eP, Uper, Eper]
        accs = [x.copy() for x in cur] if accs is None else [a + b for a, b in zip(accs, cur)]
    vC, eC, vP, eP, Uper, Eper = [x / 2 for x in accs]
    Dh, eD = pacc[0] / 2, pacc[1] / 2
    phi = cv.shapley_coeff_matrix(M) @ vC
    out = dict(tag=tag, beta=beta, prior=prior_mode, reward=reward, map="pooled",
               unit="user_cluster", L=L, family=FAMILY, nfam=NFAM, W=W, folds=finfo,
               v_grand=float(vC[-1]), median_eps=float(np.median(eC)),
               max_eps=float(eC.max()))
    for pname, pv, ev_ in [("engagement_share", share * vC[-1], share * eC[-1]),
                           ("uM_grand", Uper[-1], Eper[-1])]:
        V = cv.verdicts(vC, eC, pv, ev_, masks.astype(float))
        out[pname] = dict(blocked=int((V.state == "BLOCKED").sum()),
                          stable=int((V.state == "stable").sum()),
                          undecidable=int((V.state == "undecidable").sum()),
                          max_LB=float(V.LB.max()))
    out["engagement_share_paired"] = paired_verdicts(Dh[0], eD[0])
    out["uM_grand_paired"] = paired_verdicts(Dh[1], eD[1])
    ph = 0.5 * (pdir[0][0] + pdir[1][0]); pe = 0.5 * (pdir[0][1] + pdir[1][1])
    epsv = 0.5 * (pdir[0][2] + pdir[1][2])
    gg = float(vC[-1])
    out["direct_shapley"] = dict(
        shapley_share=[float(x / gg) for x in ph],
        eps_direct=[float(x) for x in pe], eps_v=float(epsv),
        share_upper=[float((a + b) / max(gg - epsv, 1e-9)) for a, b in zip(ph, pe)])
    out["head_overpaid_certified"] = bool(
        share[-1] > out["direct_shapley"]["share_upper"][-1])
    lc, _ = cv.least_core(vC, masks.astype(float))
    out.update(least_core=float(lc), lc_halfwidth=float(2 * eC.max()),
               core_empty_certified=bool(lc - 2 * eC.max() > 0),
               shapley_share=[float(x / vC[-1]) for x in phi],
               payout_share=[float(x) for x in share])

    # superadditivity / complementarity: does adding a group ever raise v?
    gains = []
    for c in range(NC):
        for i in range(M):
            if c >> i & 1:
                continue
            gains.append(vC[c | (1 << i)] - vC[c])
    gains = np.array(gains)
    out["complementarity"] = dict(mean_gain=float(gains.mean()),
                                  frac_positive=float((gains > 0).mean()),
                                  max_gain=float(gains.max()))

    viol = conf = tests = 0
    joiner = np.zeros(M, int); victim = np.zeros(M, int)
    worst = (0.0, None)
    for c in range(NC):
        for i in range(M):
            if c >> i & 1:
                continue
            cj = c | (1 << i)
            for a in range(M):
                if not (c >> a & 1):
                    continue
                tests += 1
                d = Uper[cj, a] - Uper[c, a]; bud = Eper[cj, a] + Eper[c, a]
                if d < -bud:
                    viol += 1; joiner[i] += 1; victim[a] += 1
                    if d < worst[0]:
                        worst = (float(d), dict(coalition=int(c), joiner=int(i),
                                                member=int(a), delta=float(d)))
                elif d > bud:
                    conf += 1
    out["monotonicity"] = dict(tests=tests, violations=viol, confirmations=conf,
                               undecided=tests - viol - conf, worst=worst[1],
                               joiner_counts=joiner.tolist(), victim_counts=victim.tolist())
    json.dump(out, open(os.path.join(OUT, f"leanaudit_{tag}.json"), "w"), indent=2)
    np.savez(os.path.join(OUT, f"leanaudit_{tag}.npz"), vC=vC, eC=eC, vP=vP, eP=eP,
             Uper=Uper, Eper=Eper, share=share, Dh=Dh, eD=eD)
    print(f"[{tag}] blocked={out['engagement_share']['blocked']}/255 "
          f"paired eng {out['engagement_share_paired']['blocked']}/{out['engagement_share_paired']['stable']}"
          f" theory {out['uM_grand_paired']['blocked']}/{out['uM_grand_paired']['stable']} "
          f"lc={lc:+.4f}+/-{2*eC.max():.4f} empty={out['core_empty_certified']} "
          f"mono={viol}/{tests} med_eps={np.median(eC):.4f} "
          f"compl(frac+)={out['complementarity']['frac_positive']:.3f} "
          f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
