# -*- coding: utf-8 -*-
"""Granularity sweep: does the audit's verdict depend on the number of groups M?

Default configuration (separable map, coalition-mean prior, click, beta=0.02,
user-cluster contract with cross-fitted propensities). Groups are M
equal-count bins of authors ranked by production impressions; M = 8 uses the
shipped exposure octiles so that row matches the main audit's grouping.

Pricing. Each configuration receives error budget delta/R whatever its size,
so a row with M groups uses L_M = ln(4 K R |F_M| / delta), |F_M| its own family.
With R = 40 and 34 reported KuaiRand configurations (10 specifications, 4 further
granularities, 20 placebo permutations) the total stays below delta, so
every row here is simultaneous with every certificate in the main audit, and
the M = 8 row reproduces the main audit's L exactly.

Usage: python granularity.py [M ...]      (default: 4 6 8 12 16)
"""
import json, math, os, sys, time
import numpy as np
import pandas as pd
import gm
from contract import fold_shares

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = gm.DATA
OUT = os.path.join(HERE, "results")
FEATS = ["user_active_degree", "follow_user_num_range", "fans_user_num_range",
         "friend_user_num_range", "register_days_range"]
SWEEP = [4, 6, 8, 12, 16]
DELTA, K, BETA, R = 0.05, 2, 0.02, 40


def L_for(M):
    return math.log(4.0 * K * R * gm.percfg(M) / DELTA)


def load_raw():
    vid = pd.read_csv(f"{DATA}/video_features_basic_pure.csv", usecols=["video_id", "author_id"])
    usr = pd.read_csv(f"{DATA}/user_features_pure.csv", usecols=["user_id"] + FEATS)
    prof_key = usr[FEATS].astype(str).agg("|".join, axis=1)
    codes, uniq = pd.factorize(prof_key)
    usr["prof"] = codes.astype(np.int16)
    Xp = pd.get_dummies(pd.Series(uniq).str.split("|", expand=True).astype(str),
                        dtype=np.float32).to_numpy()
    u2p = usr.set_index("user_id")["prof"]
    v2a = vid.set_index("video_id")["author_id"]
    frames = {}
    for name, files in [("std", ["log_standard_4_08_to_4_21_pure.csv",
                                 "log_standard_4_22_to_5_08_pure.csv"]),
                        ("rand", ["log_random_4_22_to_5_08_pure.csv"])]:
        df = pd.concat([pd.read_csv(f"{DATA}/{fn}", usecols=["user_id", "video_id", "is_click"])
                        for fn in files], ignore_index=True)
        a = df["video_id"].map(v2a)
        keep = a.notna().to_numpy()
        frames[name] = dict(user=df["user_id"].to_numpy(np.int64)[keep],
                            author=a[keep].astype(np.int64).to_numpy(),
                            video=df["video_id"].to_numpy(np.int64)[keep],
                            r=df["is_click"].to_numpy(np.float32)[keep],
                            prof=df["user_id"].map(u2p).to_numpy(np.int16)[keep])
    authors = np.sort(vid["author_id"].astype(np.int64).unique())
    return frames["std"], frames["rand"], Xp, v2a, authors


def groups_for(M, std, v2a, authors):
    if M == 8:
        return pd.read_csv(os.path.join(HERE, "author_groups.csv"))
    return gm.exposure_groups(M, pd.Series(std["video"]), v2a, authors)


def audit(M, std, rand, Xp, grp, L):
    a2g = grp.set_index("author_id")["group"]
    std = dict(std, g=pd.Series(std["author"]).map(a2g).to_numpy().astype(np.int16))
    rand = dict(rand, g=pd.Series(rand["author"]).map(a2g).to_numpy().astype(np.int16))
    t0 = time.time()
    vol = np.bincount(std["g"], weights=std["r"], minlength=M)
    share = vol / vol.sum()
    folds = []
    for ef in (0, 1):
        tr = (std["user"] % 2) == (1 - ef)
        ev = (rand["user"] % 2) == ef
        p0, rho, _ = fold_shares(rand["g"], rand["user"], ef, M, L)
        Q, prior = gm.fit_models(std, Xp, tr, M)
        uid, uinv = np.unique(rand["user"][ev], return_inverse=True)
        folds.append(gm.eval_fold(Q, prior, BETA, M, rand["g"][ev], rand["r"][ev],
                                  rand["prof"][ev], uinv, len(uid), p0, rho, L, share))
        print(f"  M={M} fold {ef} done ({time.time()-t0:.0f}s)", flush=True)
    F = {k: 0.5 * (folds[0][k] + folds[1][k]) for k in
         ("vC", "eC", "vP", "eP", "Uper", "Eper", "phi", "eps_phi", "Dh", "eD")}
    F["W"] = max(f["W"] for f in folds); F["rho"] = max(f["rho"] for f in folds)
    res = gm.summarise(F, share, M)
    res.update(L=L, runtime_s=round(time.time() - t0, 1))
    np.savez(os.path.join(OUT, f"granularity_M{M}.npz"), **{k: F[k] for k in
             ("vC", "eC", "vP", "eP", "phi", "eps_phi", "Dh", "eD")})
    return res


def main():
    Ms = [int(x) for x in sys.argv[1:]] or SWEEP
    std, rand, Xp, v2a, authors = load_raw()
    path = os.path.join(OUT, "granularity.json")
    allres = json.load(open(path)) if os.path.exists(path) else {}
    for M in Ms:
        res = audit(M, std, rand, Xp, groups_for(M, std, v2a, authors), L_for(M))
        allres[str(M)] = res
        json.dump(allres, open(path, "w"), indent=1)
        print(f"[M={M}] blocked {res['blocked']}/{res['coalitions']} paired {res['paired_blocked']}/{res['paired_stable']} theory {res['theory_blocked']}/{res['theory_stable']} "
              f"({100*res['blocked_frac']:.1f}%) decisive {100*res['decisive_frac']:.1f}% "
              f"med_eps {res['median_eps']:.4f} mono {res['mono_viol']}/{res['mono_tests']} "
              f"head {100*res['head_paid']:.1f}% vs {100*res['head_phi']:.1f}% "
              f"(<= {100*res['head_upper']:.1f}%) over={res['head_overpaid']} "
              f"W={res['W']:.1f} {res['runtime_s']}s", flush=True)


if __name__ == "__main__":
    main()
