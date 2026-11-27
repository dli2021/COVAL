# -*- coding: utf-8 -*-
"""
Two additions on top of lean_audit:

(a) Paired (Delta-OPE) Shapley certificates under the user-cluster contract.
    Each marginal v(C+i)-v(C) is certified from the per-user paired difference,
    which is far tighter than adding two coalition certificates.

(b) Resolution frontier in the correct currency. The cluster contract makes the
    independent user the sampling unit, so we vary (i) the number of users and
    (ii) the number of impressions kept per user, and show that only the former
    buys resolution.

Usage: python lean_extra.py [shapley|frontier|both]
"""
import os, sys, math, json, time
import numpy as np
import pandas as pd
import coval_lib as cv
from contract import fold_shares, corrected, PairedExcess, paired_verdicts
from lean_audit import (load_lean, fit_group_models, serving, eb, masks,
                        M, NC, L, OUT)


def per_user_tables(beta=0.02, prior_mode="coalition_mean", reward="is_click",
                    user_frac=1.0, cap=None, seed=0):
    """returns per-fold arrays of per-user creator-game contributions T[c,u]."""
    std, rand, Xp = load_lean(reward)
    rng = np.random.default_rng(seed)
    packs = []
    for ef in (0, 1):
        tr = (std["user"] % 2) == (1 - ef)
        ev = (rand["user"] % 2) == ef
        p0, rho, W = fold_shares(rand["g"], rand["user"], ef, M, L)
        Qprof, prior = fit_group_models(std, Xp, tr)
        g = rand["g"][ev]; r = rand["r"][ev]; pr = rand["prof"][ev]
        uraw = rand["user"][ev]
        if user_frac < 1.0:                      # subsample users
            uids = np.unique(uraw)
            keep = set(rng.choice(uids, max(2, int(len(uids) * user_frac)), replace=False))
            sel = np.fromiter((u in keep for u in uraw), bool, len(uraw))
            g, r, pr, uraw = g[sel], r[sel], pr[sel], uraw[sel]
        uid, uinv = np.unique(uraw, return_inverse=True)
        if cap is not None:                      # cap impressions per user
            order = np.argsort(uinv, kind="stable")
            rank = np.empty(len(uinv), np.int64)
            rank[order] = np.arange(len(uinv)) - np.repeat(
                np.r_[0, np.cumsum(np.bincount(uinv, minlength=len(uid)))[:-1]],
                np.bincount(uinv, minlength=len(uid)))
            sel = rank < cap
            g, r, pr, uinv = g[sel], r[sel], pr[sel], uinv[sel]
        Uu = len(uid)
        Nu = np.maximum(np.bincount(uinv, minlength=Uu).astype(np.float64), 1.0)
        W0 = (1.0 / p0)[g].astype(np.float32)
        combo = uinv.astype(np.int64) * M + g
        T = np.zeros((NC, Uu))
        for c in range(NC):
            S = serving(Qprof, prior, masks[c], beta, prior_mode)
            z = (S[pr, g] * W0 * r).astype(np.float64)
            cell = np.bincount(combo, weights=z, minlength=Uu * M).reshape(Uu, M) / Nu[:, None]
            T[c] = cell[:, masks[c]].sum(axis=1) if masks[c].any() else 0.0
        packs.append(dict(T=T, U=Uu, n=len(g), W=W, rho=rho))
    vol = np.bincount(std["g"], weights=std["r"], minlength=M)
    return packs, vol / vol.sum()


def shapley_delta(beta=0.02, prior_mode="coalition_mean", reward="is_click", tag=""):
    t0 = time.time()
    packs, share = per_user_tables(beta=beta, prior_mode=prior_mode, reward=reward)
    W = packs[0]["W"]
    vC = 0.5 * sum(p["T"].mean(axis=1) for p in packs)
    eC = 0.5 * sum(np.array([eb(p["T"][c].sum(), (p["T"][c] ** 2).sum(), p["U"], W)
                             for c in range(NC)]) for p in packs)
    A = cv.shapley_coeff_matrix(M)
    phi = A @ vC
    fact = [math.factorial(k) for k in range(M + 1)]
    err_pair = np.zeros(M); err_plain = np.zeros(M)
    for c in range(NC):
        s = bin(c).count("1")
        for i in range(M):
            if c >> i & 1:
                continue
            w = fact[s] * fact[M - s - 1] / fact[M]
            err_plain[i] += w * (eC[c | 1 << i] + eC[c])
            e = 0.0
            for p in packs:
                d = p["T"][c | 1 << i] - p["T"][c]
                e += 0.5 * eb(d.sum(), (d * d).sum(), p["U"], 2 * W)
            err_pair[i] += w * e
    res = dict(v_grand=float(vC[-1]),
               shapley=[float(x) for x in phi],
               shapley_share=[float(x / vC[-1]) for x in phi],
               cert_paired=[float(x) for x in err_pair],
               cert_plain=[float(x) for x in err_plain],
               payout_share=[float(x) for x in share],
               head_share_pm=[float(phi[-1] / vC[-1]), float(err_pair[-1] / vC[-1])],
               tail_share_pm=[float(phi[0] / vC[-1]), float(err_pair[0] / vC[-1])])
    res["head_overpaid_certified"] = bool(
        share[-1] > phi[-1] / vC[-1] + err_pair[-1] / vC[-1])
    res["tail_underpaid_certified"] = bool(
        share[0] < phi[0] / vC[-1] - err_pair[0] / vC[-1])
    res.update(beta=beta, prior=prior_mode, reward=reward)
    json.dump(res, open(os.path.join(OUT, f"lean_shapley_delta{tag}.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in res.items() if "cert_plain" not in k}, indent=2))
    print(f"paired vs plain certificate ratio: "
          f"{float(np.mean(err_pair / err_plain)):.3f}   {time.time()-t0:.0f}s")


def paired_eng_blocked(packs, share, eC_f):
    """Paired engagement-payout verdicts (Theorem-3-style per-user excess)."""
    Dh = np.zeros(NC); eD = np.zeros(NC)
    for p, eCk in zip(packs, eC_f):
        pe = PairedExcess(NC, M, share)
        T = p["T"]
        for c in range(NC):
            pe.add(c, masks[c].astype(float), T[c], T[-1], T[c], p["W"])
        d, e = pe.finish(L, p["rho"], T.mean(axis=1) + eCk, np.zeros(M), masks)
        Dh += 0.5 * d[0]; eD += 0.5 * e[0]
    return paired_verdicts(Dh, eD)


def frontier():
    t0 = time.time()
    rows = []
    for frac in [0.15, 0.3, 0.5, 1.0]:
        packs, share = per_user_tables(user_frac=frac)
        vC = 0.5 * sum(p["T"].mean(axis=1) for p in packs)
        eC_f = [np.array([corrected(eb(p["T"][c].sum(), (p["T"][c] ** 2).sum(),
                                       p["U"], p["W"]),
                                    p["T"][c].mean(), p["rho"])
                          for c in range(NC)]) for p in packs]
        eC = 0.5 * sum(eC_f)
        PV = paired_eng_blocked(packs, share, eC_f)
        V = cv.verdicts(vC, eC, share * vC[-1], share * eC[-1], masks.astype(float))
        rows.append(dict(axis="users", setting=frac,
                         users=sum(p["U"] for p in packs),
                         impressions=sum(p["n"] for p in packs),
                         median_eps=float(np.median(eC)),
                         blocked=int((V.state == "BLOCKED").sum()),
                         undecidable=int((V.state == "undecidable").sum()),
                         paired_blocked=PV["blocked"], paired_stable=PV["stable"]))
        print(rows[-1], f"{time.time()-t0:.0f}s")
    for cap in [3, 10, 30, None]:
        packs, share = per_user_tables(cap=cap)
        vC = 0.5 * sum(p["T"].mean(axis=1) for p in packs)
        eC_f = [np.array([corrected(eb(p["T"][c].sum(), (p["T"][c] ** 2).sum(),
                                       p["U"], p["W"]),
                                    p["T"][c].mean(), p["rho"])
                          for c in range(NC)]) for p in packs]
        eC = 0.5 * sum(eC_f)
        PV = paired_eng_blocked(packs, share, eC_f)
        V = cv.verdicts(vC, eC, share * vC[-1], share * eC[-1], masks.astype(float))
        rows.append(dict(axis="impressions_per_user", setting=cap or "all",
                         users=sum(p["U"] for p in packs),
                         impressions=sum(p["n"] for p in packs),
                         median_eps=float(np.median(eC)),
                         blocked=int((V.state == "BLOCKED").sum()),
                         undecidable=int((V.state == "undecidable").sum()),
                         paired_blocked=PV["blocked"], paired_stable=PV["stable"]))
        print(rows[-1], f"{time.time()-t0:.0f}s")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "lean_frontier.csv"), index=False)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "both"
    if mode in ("shapley", "both"):
        shapley_delta()
    if mode in ("frontier", "both"):
        frontier()
