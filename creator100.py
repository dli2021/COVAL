# -*- coding: utf-8 -*-
"""
Creator-level demonstration: M=100 players (top-100 authors; remaining catalog
is always-present background). Sampled-permutation Shapley of the creator game
with EB certificates (Thm 3c), honest resolution reporting at individual
granularity, and scaling numbers.

Purpose: (i) machinery scales (O(mM) evaluations, minutes); (ii) certificates
report their own resolution: at this exploration budget only the head of the
ladder certifies, per Theorem 1's W-dependence. Run: python creator100.py
"""
import os, math, time, json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import coval_lib as cv

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "KuaiRand-Pure", "data")
RES = os.path.join(HERE, "results")
TOP, MPERM, SUB, BETA, DELTA = 100, 40, 300_000, 0.02, 0.05

t0 = time.time()
vid = pd.read_csv(f"{DATA}/video_features_basic_pure.csv", usecols=["video_id", "author_id"])
usr = pd.read_csv(f"{DATA}/user_features_pure.csv")
std = pd.concat([pd.read_csv(f"{DATA}/log_standard_4_08_to_4_21_pure.csv"),
                 pd.read_csv(f"{DATA}/log_standard_4_22_to_5_08_pure.csv")], ignore_index=True)
rand = pd.read_csv(f"{DATA}/log_random_4_22_to_5_08_pure.csv")
v2a = vid.set_index("video_id")["author_id"]
for df in (std, rand):
    df["author_id"] = df["video_id"].map(v2a)
std = std.dropna(subset=["author_id"]).copy(); rand = rand.dropna(subset=["author_id"]).copy()
for df in (std, rand):
    df["author_id"] = df["author_id"].astype(np.int64)

top = std.groupby("author_id").size().sort_values(ascending=False).index[:TOP]
aid2p = {a: i for i, a in enumerate(top)}                 # players 0..99; background = 100
for df in (std, rand):
    df["p"] = df["author_id"].map(aid2p).fillna(TOP).astype(int)
X = pd.get_dummies(usr.set_index("user_id")[cv.FEATS].astype(str), dtype=np.float32)
std = std.merge(X, left_on="user_id", right_index=True, how="inner")
rand = rand.merge(X, left_on="user_id", right_index=True, how="inner")
fc = list(X.columns)
A = TOP + 1
p0 = np.bincount(rand["p"], minlength=A) / len(rand)
W = 1.0 / p0[p0 > 0].min()
print(f"load {time.time()-t0:.0f}s; players={TOP}+bg, W={W:.0f}, "
      f"min/max player pool share = {p0[:TOP].min():.5f}/{p0[:TOP].max():.5f}")

# per-player CTR models on train fold (fold 0 eval for the demo)
t1 = time.time()
folds = []
for ef in (0, 1):
    sub = std[std.user_id % 2 == 1 - ef]
    rnd = rand[rand.user_id % 2 == ef]
    rng = np.random.default_rng(31 + ef)
    idx = rng.choice(len(rnd), min(SUB // 2, len(rnd)), replace=False)
    rnd = rnd.iloc[idx]
    Xe = rnd[fc].to_numpy(np.float32)
    Q = np.zeros((len(rnd), A), dtype=np.float32)
    pr = np.zeros(A)
    for a in range(A):
        sg = sub[sub.p == a]
        pr[a] = sg.is_click.mean() if len(sg) else 0.0
        if len(sg) >= 100 and sg.is_click.nunique() > 1:
            clf = LogisticRegression(max_iter=200)
            clf.fit(sg[fc].to_numpy(np.float32), sg.is_click.to_numpy())
            Q[:, a] = clf.predict_proba(Xe)[:, 1]
        else:
            Q[:, a] = pr[a]
    folds.append(dict(Q=Q, R=rnd.is_click.to_numpy(np.float32), G=rnd["p"].to_numpy(),
                      pr=pr, n=len(rnd)))
print(f"fit {A} models x2 folds: {time.time()-t1:.0f}s")

def creator_value(fold, members_mask, beta=BETA):
    """creator-game value of coalition given by boolean mask over players
    (background always in training); returns per-row z for pairing."""
    Q, pr, G, R, n = fold["Q"], fold["pr"], fold["G"], fold["R"], fold["n"]
    known = np.append(members_mask, True)                  # background column known
    mu = pr[np.append(members_mask, True)].mean()
    S = np.where(known[None, :], Q, np.float32(mu))
    Sb = S / beta; Sb -= Sb.max(axis=1, keepdims=True)
    E = np.exp(Sb); P = E / E.sum(axis=1, keepdims=True)
    w = P[np.arange(n), G] / p0[G]
    memb = np.append(members_mask, False)
    return w * R * memb[G]

# sampled-permutation Shapley with paired EB certificates
t2 = time.time()
L = math.log(4.0 * (2 * MPERM * (TOP + 1)) / DELTA)
rng = np.random.default_rng(7)
marg = np.zeros((MPERM, TOP))
for t in range(MPERM):
    perm = rng.permutation(TOP)
    for f in folds:
        mask = np.zeros(TOP, dtype=bool)
        z_prev = creator_value(f, mask)
        s_prev = float(z_prev.sum(dtype=np.float64)) / f["n"]
        for pos, a in enumerate(perm):
            mask[a] = True
            z = creator_value(f, mask)
            s = float(z.sum(dtype=np.float64)) / f["n"]
            marg[t, a] += (s - s_prev) / 2.0
            s_prev = s
    if (t + 1) % 10 == 0:
        print(f"  perm {t+1}/{MPERM} ({time.time()-t2:.0f}s)")
phi = marg.mean(axis=0)
mc = np.array([cv.eb_from_array(marg[:, a], 2.0, L) for a in range(TOP)])  # EB certificate (range-dominated at small m)
from scipy import stats
tq = stats.t.ppf(0.975, MPERM - 1)
tint = tq * marg.std(axis=0, ddof=1) / math.sqrt(MPERM)   # approximate Student-t interval
np.savez(os.path.join(RES, "creator100_marg.npz"), marg=marg, players=np.array(top))
order = np.argsort(-phi)
sep = sum(phi[order[i]] - mc[order[i]] > phi[order[i + 1]] + mc[order[i + 1]]
          for i in range(TOP - 1))
sep_t = sum(phi[order[i]] - tint[order[i]] > phi[order[i + 1]] + tint[order[i + 1]]
            for i in range(TOP - 1))
out = dict(players=TOP, perms=MPERM, eval_rows=int(sum(f["n"] for f in folds)),
           W=float(W), wall_s=round(time.time() - t0),
           shapley_top5=[[int(top[order[k]]), float(phi[order[k]]), float(mc[order[k]]),
                          float(tint[order[k]])] for k in range(5)],
           certified_adjacent_separations=int(sep),
           t_adjacent_separations=int(sep_t),
           median_mc_halfwidth=float(np.median(mc)),
           median_t_halfwidth=float(np.median(tint)),
           note="EB certificate range-dominated at m=40 (resolution honesty); "
                "t-intervals approximate, reported as such")
json.dump(out, open(os.path.join(RES, "creator100.json"), "w"), indent=2)
print(json.dumps(out, indent=2))
