# -*- coding: utf-8 -*-
"""
RQ6 — valuation baselines vs COVAL on the SAME deployment yardstick.

Utility axis:  loss-utility (biased std-log validation; what Data-Shapley-family
               methods use) vs counterfactual deployment utility (our game v_P).
Index axis:    LOO / exact Shapley / exact Banzhaf (+ KNN-Shapley, influence,
               naive volume/ctr shares, random reference).
Yardstick:     group addition/removal curves READ OFF the estimated platform
               game (all 256 deployment values known), + tau vs phi_P.

Note: exact Shapley on the loss game IS the idealized target that TMC/
Fast-DataShapley approximate; we compare against the strongest version.
"""
import os, math, json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.stats import kendalltau
import coval_lib as cv

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "KuaiRand-Pure", "data")
OUT = os.path.join(HERE, "results")
M = 8
NC = 1 << M
masks = np.array([[bool(c >> g & 1) for g in range(M)] for c in range(NC)])
rng = np.random.default_rng(11)

std, rand, feat_cols = cv.load_kuairand_pure(DATA, os.path.join(HERE, "author_groups.csv"))
games = pd.read_csv(os.path.join(OUT, "games_main.csv"))
v_P = games["v_P"].to_numpy()
A = cv.shapley_coeff_matrix(M)
phi_P = A @ v_P

# ---------- loss-utility game on biased std validation ----------
def fit_models(sub):
    mods, priors = [], []
    for g in range(M):
        sg = sub[sub["g"] == g]
        priors.append(sg["is_click"].mean() if len(sg) else 0.0)
        if len(sg) >= 50 and sg["is_click"].nunique() > 1:
            clf = LogisticRegression(max_iter=300)
            clf.fit(sg[feat_cols].to_numpy(np.float32), sg["is_click"].to_numpy())
            mods.append(clf)
        else:
            mods.append(None)
    return mods, priors

w_loss_folds = []
for ef in (0, 1):
    tf = 1 - ef
    sub = std[std["user_id"] % 2 == tf]
    val = std[std["user_id"] % 2 == ef]
    if len(val) > 200_000:
        val = val.sample(200_000, random_state=ef)
    mods, priors = fit_models(sub)
    Xv = val[feat_cols].to_numpy(np.float32)
    Qv = np.zeros((len(val), M), dtype=np.float32)
    for g in range(M):
        Qv[:, g] = mods[g].predict_proba(Xv)[:, 1] if mods[g] is not None else priors[g]
    gv = val["g"].to_numpy(); yv = val["is_click"].to_numpy()
    cnt = np.array([ (sub["g"] == g).sum() for g in range(M) ], dtype=float)
    csum = np.array([ sub.loc[sub["g"] == g, "is_click"].sum() for g in range(M) ], dtype=float)
    w = np.zeros(NC)
    rowq = Qv[np.arange(len(val)), gv]
    for c in range(NC):
        inC = masks[c][gv]
        mu = csum[masks[c]].sum() / max(cnt[masks[c]].sum(), 1.0) if c else 0.5
        pred = np.where(inC, rowq, mu)
        # AUC needs variation; constant predictions on out-groups still fine
        w[c] = roc_auc_score(yv, pred) if 0 < yv.mean() < 1 else 0.5
    w_loss_folds.append(w)
w_loss = 0.5 * (w_loss_folds[0] + w_loss_folds[1])

def banzhaf(v):
    b = np.zeros(M)
    for c in range(NC):
        for i in range(M):
            if not c >> i & 1:
                b[i] += (v[c | 1 << i] - v[c]) / (1 << (M - 1))
    return b

def loo(v):
    return np.array([v[NC - 1] - v[(NC - 1) ^ (1 << i)] for i in range(M)])

# ---------- KNN-Shapley (Jia et al. 2019) on std subsample ----------
def knn_shapley(K=5, n_tr=20_000, n_val=5_000):
    tr = std[std["user_id"] % 2 == 1].sample(n_tr, random_state=3)
    va = std[std["user_id"] % 2 == 0].sample(n_val, random_state=4)
    Gtr = tr["g"].to_numpy()
    Xtr = np.hstack([tr[feat_cols].to_numpy(np.float32), np.eye(M, dtype=np.float32)[Gtr]])
    Xva = np.hstack([va[feat_cols].to_numpy(np.float32), np.eye(M, dtype=np.float32)[va["g"].to_numpy()]])
    ytr = tr["is_click"].to_numpy(); yva = va["is_click"].to_numpy()
    s = np.zeros(n_tr)
    r_idx = np.arange(n_tr - 1, dtype=np.float64)          # r = 0..n-2
    scale = np.minimum(K, r_idx + 1) / (K * (r_idx + 1))
    for j in range(n_val):
        d = ((Xtr - Xva[j]) ** 2).sum(axis=1)
        order = np.argsort(d)
        e = (ytr[order] == yva[j]).astype(np.float64)
        diff = (e[:-1] - e[1:]) * scale                     # vectorized recursion steps
        sj_ord = np.empty(n_tr)
        sj_ord[-1] = e[-1] / n_tr
        sj_ord[:-1] = sj_ord[-1] + diff[::-1].cumsum()[::-1]
        s[order] += sj_ord
    out = np.zeros(M)
    for g in range(M):
        out[g] = s[Gtr == g].sum()
    return out

# ---------- influence functions (group-summed) on std subsample ----------
def influence(n_tr=100_000, n_val=50_000, lam=1e-4):
    tr = std[std["user_id"] % 2 == 1].sample(n_tr, random_state=5)
    va = std[std["user_id"] % 2 == 0].sample(n_val, random_state=6)
    def design(df):
        return np.hstack([df[feat_cols].to_numpy(np.float32),
                          np.eye(M, dtype=np.float32)[df["g"].to_numpy()]])
    Xt, Xv = design(tr), design(va)
    yt, yv = tr["is_click"].to_numpy(), va["is_click"].to_numpy()
    clf = LogisticRegression(max_iter=500, C=1.0 / (lam * n_tr))
    clf.fit(Xt, yt)
    pt = clf.predict_proba(Xt)[:, 1]; pv = clf.predict_proba(Xv)[:, 1]
    d = Xt.shape[1]
    H = (Xt * (pt * (1 - pt))[:, None]).T @ Xt / n_tr + lam * np.eye(d)
    gval = Xv.T @ (pv - yv) / n_val
    Hi_g = np.linalg.solve(H, gval)
    per = -((pt - yt)[:, None] * Xt) @ Hi_g   # -grad_i^T H^-1 grad_val
    out = np.zeros(M)
    Gtr = tr["g"].to_numpy()
    for g in range(M):
        out[g] = per[Gtr == g].sum()
    return out

vol = std.groupby("g")["is_click"].sum().to_numpy()
ctr = std.groupby("g")["is_click"].mean().to_numpy()
print("computing KNN-Shapley...")
knn = knn_shapley()
print("computing influence...")
infl = influence()

methods = {
    "COVAL_Shapley(v_P)": phi_P,
    "LOO(v_P)": loo(v_P),
    "Banzhaf(v_P)": banzhaf(v_P),
    "LossGame_Shapley[TMC/FastDS target]": A @ w_loss,
    "LossGame_LOO": loo(w_loss),
    "LossGame_Banzhaf": banzhaf(w_loss),
    "KNN_Shapley19": knn,
    "InfluenceFunc": infl,
    "Naive_volume_share": vol.astype(float),
    "Naive_ctr": ctr,
}

# ---------- yardstick: addition/removal curves on the deployment game ----------
def curves(rank_desc):
    add = [v_P[0]]
    m = 0
    for g in rank_desc:
        m |= 1 << g
        add.append(v_P[m])
    rem = [v_P[NC - 1]]
    m = NC - 1
    for g in rank_desc:
        m &= ~(1 << g)
        rem.append(v_P[m])
    return np.array(add), np.array(rem)

def greedy_oracle():
    m, seq = 0, [v_P[0]]
    left = set(range(M))
    while left:
        g = max(left, key=lambda x: v_P[m | 1 << x])
        m |= 1 << g; left.remove(g); seq.append(v_P[m])
    return np.array(seq)

oracle_add = greedy_oracle()
rand_adds = []
for _ in range(200):
    perm = rng.permutation(M)
    rand_adds.append(curves(perm)[0])
rand_add = np.mean(rand_adds, axis=0)

rows = []
for name, score in methods.items():
    order = list(np.argsort(-np.asarray(score)))
    add, rem = curves(order)
    rows.append(dict(method=name,
                     add_auc=float(add.mean()), rem_auc=float(rem.mean()),
                     tau_vs_phiP=float(kendalltau(score, phi_P).statistic),
                     top1=order[0], ranking="".join(map(str, order))))
T = pd.DataFrame(rows).sort_values("add_auc", ascending=False)
T.to_csv(os.path.join(OUT, "rq6_table.csv"), index=False)
ref = dict(oracle_add_auc=float(oracle_add.mean()), random_add_auc=float(rand_add.mean()),
           v_empty=float(v_P[0]), v_grand=float(v_P[-1]))
rep = ["# RQ6: valuation baselines on the deployment yardstick\n",
       f"reference: {json.dumps(ref)}\n",
       T.to_markdown(index=False, floatfmt=".4f"),
       "\nreading: add_auc higher=better (value of data added early); "
       "rem_auc lower=better; LossGame_* use the biased std-log AUC utility "
       "(the exact object TMC/Fast-DataShapley approximate)."]
with open(os.path.join(OUT, "report_rq6.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(rep))
print("\n".join(rep[-2:]))
print(json.dumps(ref))
