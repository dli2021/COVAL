# -*- coding: utf-8 -*-
"""
RQ5(a) — transplant: the full COVAL audit replicated on OBD (ZOZO fashion).

Design mirrors KuaiRand exactly:
  suppliers = M=8 item octiles by BTS-log exposure volume (production favorites);
  training data D_C = BTS-log rows on C's items (biased production feedback);
  eval slice = uniform-random log (pscore = 1/80 per item -> group p0 = |group|/80);
  same three games, creator-game audit, least-core, engagement-share payout.
Cross-fit: OBD has no user id -> row-level 2-fold split (noted in paper).
"""
import os, math, json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from scipy.stats import kendalltau
import coval_lib as cv

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "data", "obd_full", "open_bandit_dataset")
OUT = os.path.join(HERE, "results")
M, BETA, DELTA = 8, 0.02, 0.05
NC = 1 << M
FAMILY = 2 * 3 * NC * int(os.environ.get("NFAM", "1"))
L = math.log(4.0 * FAMILY / DELTA)
masks = np.array([[bool(c >> g & 1) for g in range(M)] for c in range(NC)])
UF = ["user_feature_0", "user_feature_1", "user_feature_2", "user_feature_3"]

def load(policy):
    p = os.path.join(ROOT, policy, "all", "all.csv")
    df = pd.read_csv(p, usecols=["item_id", "position", "click"] + UF)
    return df

bts, rnd = load("bts"), load("random")
vol_items = bts.groupby("item_id").size()
order = vol_items.reindex(range(80), fill_value=0).sort_values(kind="mergesort").index
g_of_item = pd.Series((np.arange(80) * M // 80).astype(int), index=order).sort_index()
for df in (bts, rnd):
    df["g"] = df["item_id"].map(g_of_item).astype(int)

# context: top-frequent levels of each hashed user feature (cap 12 each) + position
Xcols = []
for c in UF + ["position"]:
    top = rnd[c].value_counts().index[:12]
    for t in top:
        col = f"{c}={t}"
        Xcols.append(col)
        for df in (bts, rnd):
            df[col] = (df[c] == t).astype(np.float32)

p0 = np.array([(g_of_item == g).sum() / 80.0 for g in range(M)])
rng = np.random.default_rng(2)
bts["fold"] = rng.integers(0, 2, len(bts))
rnd["fold"] = np.random.default_rng(3).integers(0, 2, len(rnd))

folds = []
for ef in (0, 1):
    sub = bts[bts["fold"] == 1 - ef]
    if len(sub) > 3_000_000:
        sub = sub.sample(3_000_000, random_state=ef)
    ev = rnd[rnd["fold"] == ef]
    Xe = ev[Xcols].to_numpy(np.float32)
    Q = np.zeros((len(ev), M), dtype=np.float32)
    prior = {}
    for g in range(M):
        sg = sub[sub["g"] == g]
        prior[g] = (float(sg["click"].sum()), int(len(sg)))
        if len(sg) >= 100 and sg["click"].nunique() > 1:
            clf = LogisticRegression(max_iter=300)
            clf.fit(sg[Xcols].to_numpy(np.float32), sg["click"].to_numpy())
            Q[:, g] = clf.predict_proba(Xe)[:, 1]
        else:
            Q[:, g] = prior[g][0] / max(prior[g][1], 1)
    folds.append(dict(Q=Q, R=ev["click"].to_numpy(np.float32), G=ev["g"].to_numpy(),
                      U=np.arange(len(ev)), n_users=len(ev), prior=prior))
    print(f"fold {ef}: eval n={len(ev)}, train n={len(sub)}")

def game(scope):
    vs, es = [], []
    for f in folds:
        n = f["Q"].shape[0]
        W0 = (1.0 / p0)[f["G"]].astype(np.float32)
        B = float(1.0 / p0.min())
        v = np.zeros(NC); e = np.zeros(NC)
        ar = np.arange(n)
        for c in range(NC):
            P = cv.policy_matrix(f, masks[c], "dat" if scope != "cat" else "cat", BETA)
            if P is None:
                continue
            w = P[ar, f["G"]] * W0
            z = w * f["R"]
            if scope == "members":
                z = z * masks[c][f["G"]]
            s1 = float(z.sum(dtype=np.float64)); s2 = float((z.astype(np.float64) ** 2).sum())
            v[c] = s1 / n
            e[c] = cv.eb_from_moments(s1, s2, n, B, L)
        vs.append(v); es.append(e)
    return 0.5 * (vs[0] + vs[1]), 0.5 * (es[0] + es[1])

vP, eP = game("total")
vC, eC = game("members")
A = cv.shapley_coeff_matrix(M)
phiP, phiC = A @ vP, A @ vC
vol = bts.groupby("g")["click"].sum().to_numpy().astype(float)
p_es = vol / vol.sum() * vC[-1]
eta_es = vol / vol.sum() * eC[-1]
V = cv.verdicts(vC, eC, p_es, eta_es, masks.astype(float))
e_lc, _ = cv.least_core(vC, masks.astype(float))
tau = kendalltau(vol, phiP).statistic

res = dict(
    n_eval=[int(f["Q"].shape[0]) for f in folds],
    W=float(1 / p0.min()), rand_ctr=float(rnd["click"].mean()),
    v_grand=float(vC[-1]), v_empty_P=float(vP[0]),
    median_eps_creator=float(np.median(eC)),
    verdicts=dict(stable=int((V.state == "stable").sum()),
                  BLOCKED=int((V.state == "BLOCKED").sum()),
                  undecidable=int((V.state == "undecidable").sum())),
    least_core=float(e_lc), lc_pm=float(2 * eC.max()),
    tau_vol_phiP=float(tau),
    phi_creator=[float(x) for x in phiC],
    payout_es=[float(x) for x in p_es],
    grand_gap_P=float(vP[-1] - vP[0] - sum(vP[1 << g] - vP[0] for g in range(M))),
)
with open(os.path.join(OUT, "obd_market.json"), "w") as f:
    json.dump(res, f, indent=2)
print(json.dumps(res, indent=2))
