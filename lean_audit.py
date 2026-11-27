# -*- coding: utf-8 -*-
"""
Memory-lean, exact reimplementation of the cluster-valid audit.

The five user features are categorical, so the 27,285 users collapse to 1,813
distinct profiles. Everything the pipeline needs (per-group CTR models, serving
distributions, per-coalition values) is a function of the profile, so models are
fitted on aggregated profile counts (exactly equivalent to fitting on rows, by
sufficiency of the counts for the logistic likelihood) and serving probabilities
are computed on the 1,813 x M profile grid instead of the n x M row grid.

Statistical contract (v2, responding to the review):
  * point estimates are post-stratified: IPS with the empirical group frequency
    equals sum_g (1/n_g) sum_{j in g} pi(g|x_j) r_j, so no propensity is assumed;
  * the sampling unit is the user, not the impression: per-user contributions
    T_u = (1/N_u) sum_{j in u} w_j r_j are i.i.d. across users and bounded by W;
  * two-sided empirical Bernstein with L = ln(4 K |F| / delta).

Usage: python lean_audit.py <tag> [beta] [prior] [reward] [--imp]
"""
import os, sys, math, json, time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import coval_lib as cv
from contract import fold_shares, corrected, percfg, PairedExcess, paired_verdicts

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "KuaiRand-Pure", "data")
OUT = os.path.join(HERE, "results")
FEATS = ["user_active_degree", "follow_user_num_range", "fans_user_num_range",
         "friend_user_num_range", "register_days_range"]
M, DELTA, K = 8, 0.05, 2
NC = 1 << M
# NFAM prices the union bound over every reported configuration, not just one:
# each temperature, reward, prior, contract and training map defines a different
# characteristic function and therefore its own family.
NFAM = int(os.environ.get("NFAM", "1"))
# Per configuration: coalition values for three games; per-group payouts; DIRECT
# Shapley certificates for two games (2M, not 2*M*2^(M-1): phi_i is itself a mean
# of i.i.d. per-user quantities, so empirical Bernstein applies to it directly);
# per-member values for the monotonicity tests.
# + M cross-fitted group shares (the certified propensity term).
PERCFG = percfg(M)
FAMILY = K * PERCFG * NFAM
L = math.log(4.0 * FAMILY / DELTA)
masks = np.array([[bool(c >> g & 1) for g in range(M)] for c in range(NC)])


def eb(s1, s2, n, rng_b, L=L):
    var = max(0.0, (s2 - s1 * s1 / n) / (n - 1))
    return math.sqrt(2 * var * L / n) + 7 * rng_b * L / (3 * (n - 1))


def load_lean(reward="is_click"):
    vid = pd.read_csv(f"{DATA}/video_features_basic_pure.csv", usecols=["video_id", "author_id"])
    usr = pd.read_csv(f"{DATA}/user_features_pure.csv", usecols=["user_id"] + FEATS)
    gfile = os.environ.get("GROUPS_CSV", "author_groups.csv")
    grp = pd.read_csv(os.path.join(HERE, gfile)).set_index("author_id")["group"]
    prof_key = usr[FEATS].astype(str).agg("|".join, axis=1)
    codes, uniq = pd.factorize(prof_key)
    usr["prof"] = codes.astype(np.int16)
    Xp = pd.get_dummies(pd.Series(uniq).str.split("|", expand=True).astype(str),
                        dtype=np.float32).to_numpy()
    u2p = usr.set_index("user_id")["prof"]
    v2a = vid.set_index("video_id")["author_id"]

    cols = ["user_id", "video_id", reward]
    frames = {}
    for name, files in [("std", ["log_standard_4_08_to_4_21_pure.csv",
                                 "log_standard_4_22_to_5_08_pure.csv"]),
                        ("rand", ["log_random_4_22_to_5_08_pure.csv"])]:
        parts = [pd.read_csv(f"{DATA}/{fn}", usecols=cols) for fn in files]
        df = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
        a = df["video_id"].map(v2a)
        keep = a.notna()
        df = df[keep]
        g = a[keep].astype(np.int64).map(grp).to_numpy().astype(np.int8)
        frames[name] = dict(user=df["user_id"].to_numpy(np.int64),
                            g=g, r=df[reward].to_numpy(np.float32),
                            prof=df["user_id"].map(u2p).to_numpy(np.int16))
        del df, a
    return frames["std"], frames["rand"], Xp


def fit_group_models(std, Xp, tr_mask):
    """weighted logistic per group on aggregated (profile, label) counts."""
    npf = Xp.shape[0]
    Qprof = np.zeros((npf, M), dtype=np.float32)
    prior = {}
    for g in range(M):
        sel = tr_mask & (std["g"] == g)
        p, y = std["prof"][sel], std["r"][sel]
        tot = len(p); pos = float(y.sum())
        prior[g] = (pos, tot)
        if tot < 50 or pos == 0 or pos == tot:
            Qprof[:, g] = pos / max(tot, 1)
            continue
        c1 = np.bincount(p, weights=y, minlength=npf)
        c0 = np.bincount(p, minlength=npf) - c1
        X = np.vstack([Xp, Xp]); yy = np.r_[np.ones(npf), np.zeros(npf)]
        w = np.r_[c1, c0]
        nz = w > 0
        clf = LogisticRegression(max_iter=300)
        clf.fit(X[nz], yy[nz], sample_weight=w[nz])
        Qprof[:, g] = clf.predict_proba(Xp)[:, 1]
    return Qprof, prior


def serving_catalog(Qprof, cmask, beta):
    """Catalog game: the policy trained on all groups, serving only C's items
    (softmax renormalized over C; probability zero outside C)."""
    S = np.zeros(Qprof.shape, dtype=np.float32)
    Cl = np.where(cmask)[0]
    if len(Cl):
        Z = Qprof[:, Cl] / np.float32(beta)
        Z -= Z.max(axis=1, keepdims=True)
        np.exp(Z, out=Z)
        S[:, Cl] = Z / Z.sum(axis=1, keepdims=True)
    return S


def serving(Qprof, prior, cmask, beta, prior_mode):
    Cl = np.where(cmask)[0]
    if prior_mode == "coalition_mean":
        sc = sum(prior[g][0] for g in Cl); nn = sum(prior[g][1] for g in Cl)
    else:
        sc = sum(prior[g][0] for g in range(M)); nn = sum(prior[g][1] for g in range(M))
    mu = np.float32(sc / nn if nn > 0 else 0.0)
    S = np.full(Qprof.shape, mu, dtype=np.float32)
    if len(Cl):
        S[:, Cl] = Qprof[:, Cl]
    S = S / np.float32(beta)
    S -= S.max(axis=1, keepdims=True)
    np.exp(S, out=S)
    S /= S.sum(axis=1, keepdims=True)
    return S


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "main"
    beta = float(sys.argv[2]) if len(sys.argv) > 2 else 0.02
    prior_mode = sys.argv[3] if len(sys.argv) > 3 else "coalition_mean"
    reward = sys.argv[4] if len(sys.argv) > 4 else "is_click"
    impression_unit = "--imp" in sys.argv
    t0 = time.time()
    std, rand, Xp = load_lean(reward)
    W = float(M / 1.0)  # replaced per fold below
    print(f"loaded {time.time()-t0:.0f}s  n_std={len(std['g'])} n_rand={len(rand['g'])} "
          f"profiles={Xp.shape[0]} W={W:.2f} L={L:.3f}")

    vol = np.bincount(std["g"], weights=std["r"], minlength=M)
    share = vol / vol.sum()
    accs = None
    finfo = []
    pacc = None
    vP_folds = []; vC_folds = []; rclick_folds = []
    for ef in (0, 1):
        tr = (std["user"] % 2) == (1 - ef)
        ev = (rand["user"] % 2) == ef
        # shares from the OTHER fold: weights are constants given that fold
        p0, rho, W = fold_shares(rand["g"], rand["user"], ef, M, L)
        Qprof, prior = fit_group_models(std, Xp, tr)
        g = rand["g"][ev]; r = rand["r"][ev]; pr = rand["prof"][ev]
        uid, uinv = np.unique(rand["user"][ev], return_inverse=True)
        Uu, n = len(uid), len(g)
        Nu = np.maximum(np.bincount(uinv, minlength=Uu).astype(np.float64), 1.0)
        W0 = (1.0 / p0)[g].astype(np.float32)
        combo = uinv.astype(np.int64) * M + g
        vC = np.zeros(NC); eC = np.zeros(NC); vP = np.zeros(NC); eP = np.zeros(NC)
        Uper = np.zeros((NC, M)); Eper = np.zeros((NC, M))
        vK = np.zeros(NC); eK = np.zeros(NC)
        pe = PairedExcess(NC, M, share)
        for c in [NC - 1] + list(range(NC - 1)):     # grand coalition first (paired excess)
            S = serving(Qprof, prior, masks[c], beta, prior_mode)
            z = (S[pr, g] * W0 * r).astype(np.float64)
            cell = np.bincount(combo, weights=z, minlength=Uu * M).reshape(Uu, M)
            if impression_unit:                      # original contract, for comparison
                s1, s2 = z.sum(), (z * z).sum()
                vP[c] = s1 / n; eP[c] = eb(s1, s2, n, W)
                zc = z * masks[c][g]
                vC[c] = zc.sum() / n; eC[c] = eb(zc.sum(), (zc * zc).sum(), n, W)
                Uper[c] = cell.sum(axis=0) / n
                Eper[c] = [eb((z * (g == a)).sum(), ((z * (g == a)) ** 2).sum(), n, W)
                           for a in range(M)]
                if c == NC - 1:
                    zG = z.copy()
                pe.add(c, masks[c].astype(float), zc, zG, zG * masks[c][g], W)
            else:                                    # user-cluster contract
                cell = cell / Nu[:, None]
                Tp = cell.sum(axis=1)
                vP[c] = Tp.mean(); eP[c] = eb(Tp.sum(), (Tp * Tp).sum(), Uu, W)
                Tc = cell[:, masks[c]].sum(axis=1) if masks[c].any() else np.zeros(Uu)
                vC[c] = Tc.mean(); eC[c] = eb(Tc.sum(), (Tc * Tc).sum(), Uu, W)
                Uper[c] = cell.mean(axis=0)
                Eper[c] = [eb(cell[:, a].sum(), (cell[:, a] ** 2).sum(), Uu, W)
                           for a in range(M)]
                SK = serving_catalog(Qprof, masks[c], beta)
                zk = (SK[pr, g] * W0 * r).astype(np.float64)
                Tk = np.bincount(uinv, weights=zk, minlength=Uu) / Nu
                vK[c] = Tk.mean(); eK[c] = eb(Tk.sum(), (Tk * Tk).sum(), Uu, W)
                if c == NC - 1:
                    TG = Tc.copy(); cellG = cell.copy()
                pe.add(c, masks[c].astype(float), Tc, TG, cellG[:, masks[c]].sum(axis=1), W)
        # fold the certified propensity term into every half-width
        eC = np.array([corrected(e, v, rho) for e, v in zip(eC, vC)])
        eP = np.array([corrected(e, v, rho) for e, v in zip(eP, vP)])
        eK = np.array([corrected(e, v, rho) for e, v in zip(eK, vK)])
        Eper = np.array([[corrected(e, v, rho) for e, v in zip(er, vr)]
                         for er, vr in zip(Eper, Uper)])
        Dh, eD = pe.finish(L, rho, vC + eC, Uper[-1] + Eper[-1], masks)
        vP_folds.append(vP.copy()); vC_folds.append(vC.copy())
        rclick_folds.append(np.bincount(g, weights=r, minlength=M))
        pacc = [Dh, eD] if pacc is None else [pacc[0] + Dh, pacc[1] + eD]
        finfo.append(dict(users=int(Uu), impressions=int(n), Nu_max=int(Nu.max()),
                          Nu_mean=float(Nu.mean()), rho=rho, W=W))
        cur = [vC, eC, vP, eP, Uper, Eper, vK, eK]
        accs = [x.copy() for x in cur] if accs is None else [a + b for a, b in zip(accs, cur)]
        print(f"  fold {ef}: users={Uu} n={n} ({time.time()-t0:.0f}s)")
    vC, eC, vP, eP, Uper, Eper, vK, eK = [x / 2 for x in accs]
    Dh, eD = pacc[0] / 2, pacc[1] / 2
    W = max(f["W"] for f in finfo)

    A = cv.shapley_coeff_matrix(M)
    phi = A @ vC
    out = dict(tag=tag, beta=beta, prior=prior_mode, reward=reward,
               unit="impression" if impression_unit else "user_cluster",
               L=L, family=FAMILY, W=W, folds=finfo, v_grand=float(vC[-1]),
               median_eps=float(np.median(eC)), max_eps=float(eC.max()))
    for pname, pv, ev_ in [("engagement_share", share * vC[-1], share * eC[-1]),
                           ("uM_grand", Uper[-1], Eper[-1])]:
        V = cv.verdicts(vC, eC, pv, ev_, masks.astype(float))
        out[pname] = dict(blocked=int((V.state == "BLOCKED").sum()),
                          stable=int((V.state == "stable").sum()),
                          undecidable=int((V.state == "undecidable").sum()),
                          max_LB=float(V.LB.max()))
    out["engagement_share_paired"] = paired_verdicts(Dh[0], eD[0])
    out["uM_grand_paired"] = paired_verdicts(Dh[1], eD[1])
    lc, _ = cv.least_core(vC, masks.astype(float))
    out.update(least_core=float(lc), lc_halfwidth=float(2 * eC.max()),
               core_empty_certified=bool(lc - 2 * eC.max() > 0),
               shapley_share=[float(x / vC[-1]) for x in phi],
               payout_share=[float(x) for x in share])

    viol = conf = tests = 0
    worst = (0.0, None); joiner = np.zeros(M, int); victim = np.zeros(M, int)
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
                                                member=int(a), delta=float(d),
                                                budget=float(bud)))
                elif d > bud:
                    conf += 1
    out["monotonicity"] = dict(tests=tests, violations=viol, confirmations=conf,
                               undecided=tests - viol - conf, worst=worst[1],
                               joiner_counts=joiner.tolist(), victim_counts=victim.tolist())
    json.dump(out, open(os.path.join(OUT, f"leanaudit_{tag}.json"), "w"), indent=2)
    np.savez(os.path.join(OUT, f"leanaudit_{tag}.npz"), vC=vC, eC=eC, vP=vP, eP=eP,
             Uper=Uper, Eper=Eper, share=share, Dh=Dh, eD=eD, vK=vK, eK=eK,
             vP_folds=np.array(vP_folds), vC_folds=np.array(vC_folds),
             rclick_folds=np.array(rclick_folds))
    print(f"[{tag}] blocked(eng)={out['engagement_share']['blocked']}/255  "
          f"paired eng {out['engagement_share_paired']['blocked']}/{out['engagement_share_paired']['stable']}"
          f" theory {out['uM_grand_paired']['blocked']}/{out['uM_grand_paired']['stable']}  "
          f"least-core={lc:+.4f}+/-{2*eC.max():.4f} empty={out['core_empty_certified']}  "
          f"mono={viol}/{tests}  med_eps={np.median(eC):.4f}  {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
