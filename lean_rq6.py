# -*- coding: utf-8 -*-
"""
Valuation baselines on one deployment yardstick, scored out of sample.

Each method ranks the eight groups; the ranking is scored by the area under the
addition curve (and the removal curve) of the platform game. To keep the
evaluation out of sample, rankings that use the counterfactual game are computed
on one cross-fitting fold's game and scored on the OTHER fold's game, and the
two directions are averaged. The greedy oracle and the random reference are
computed on the scoring fold. Rankings that do not use our estimand (the
loss-utility family, KNN-Shapley, influence functions, naive production shares)
come from rq6_baselines.py. The randomized-slice click share ranks groups by
their share of clicks on the randomized slice of the ranking fold: the
exposure-debiased engagement share.
"""
import os
import numpy as np
import pandas as pd
import coval_lib as cv

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
M = 8
NC = 1 << M
d = np.load(os.path.join(OUT, "leanaudit_main.npz"))
VPF = d["vP_folds"]                       # (2, NC) platform game per fold
RCL = d["rclick_folds"]                   # (2, M) randomized-slice clicks per fold
A = cv.shapley_coeff_matrix(M)


def banzhaf(v):
    b = np.zeros(M)
    for c in range(NC):
        for i in range(M):
            if not (c >> i & 1):
                b[i] += (v[c | 1 << i] - v[c]) / (1 << (M - 1))
    return b


def loo(v):
    return np.array([v[NC - 1] - v[(NC - 1) ^ (1 << i)] for i in range(M)])


def curves(order, v):
    add = [v[0]]; m = 0
    for g in order:
        m |= 1 << g; add.append(v[m])
    rem = [v[NC - 1]]; m = NC - 1
    for g in order:
        m &= ~(1 << g); rem.append(v[m])
    return float(np.mean(add)), float(np.mean(rem))


def oracle_random(v):
    m, seq, left = 0, [v[0]], set(range(M))
    while left:
        g = max(left, key=lambda x: v[m | 1 << x]); m |= 1 << g; left.remove(g); seq.append(v[m])
    rng = np.random.default_rng(11)
    return float(np.mean(seq)), float(np.mean([curves(list(rng.permutation(M)), v)[0]
                                               for _ in range(200)]))


old = pd.read_csv(os.path.join(OUT, "rq6_table.csv")).set_index("method")
fixed = {
    "Shapley / LOO / Banzhaf (loss utility)": "LossGame_Shapley[TMC/FastDS target]",
    "KNN-Shapley (loss utility)": "KNN_Shapley19",
    "Naive volume / CTR share": "Naive_volume_share",
    "Influence functions (group)": "InfluenceFunc"}
ref = [oracle_random(VPF[f]) for f in (0, 1)]
rows = []
names = ["Shapley (counterfactual)", "LOO (counterfactual)", "Banzhaf (counterfactual)",
         "Randomized-slice click share"] + list(fixed)
for name in names:
    adds, rems, norms, ranks = [], [], [], []
    for rank_f in (0, 1):
        score_f = 1 - rank_f
        vr = VPF[rank_f]
        if name.startswith("Shapley (c"):
            order = list(np.argsort(-(A @ vr)))
        elif name.startswith("LOO"):
            order = list(np.argsort(-loo(vr)))
        elif name.startswith("Banzhaf"):
            order = list(np.argsort(-banzhaf(vr)))
        elif name.startswith("Randomized"):
            order = list(np.argsort(-RCL[rank_f]))
        else:
            order = [int(x) for x in str(old.loc[fixed[name], "ranking"])]
        a, r = curves(order, VPF[score_f])
        orc, rnd = ref[score_f]
        adds.append(a); rems.append(r); norms.append((a - rnd) / (orc - rnd))
        ranks.append("".join(map(str, order)))
    rows.append(dict(method=name, add_auc=np.mean(adds), removal_auc=np.mean(rems),
                     normalized=np.mean(norms), ranking_fold0=ranks[0], ranking_fold1=ranks[1]))
T = pd.DataFrame(rows).sort_values("add_auc", ascending=False)
T.to_csv(os.path.join(OUT, "lean_rq6_table.csv"), index=False)
orc = np.mean([x[0] for x in ref]); rnd = np.mean([x[1] for x in ref])
print(f"oracle={orc:.4f}  random={rnd:.4f}  (scoring-fold means)")
print(T.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
