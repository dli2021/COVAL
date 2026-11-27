# -*- coding: utf-8 -*-
"""
COVAL estimator library — rigorous implementation of proofs.md.

Conventions:
  coalition = bitmask int in [0, 2^M); masks[c] = boolean M-vector.
  All certificates: two-sided empirical Bernstein at per-estimate budget
  delta2 = DELTA / FAMILY, L = ln(4/delta2)  (proofs.md Thm 1).
  Cross-fit merge: v = mean of folds, eps = mean of fold radii (triangle).
"""
import itertools, math
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from scipy.optimize import linprog

# ---------- certificates ----------

def eb_from_moments(s1, s2, n, rng, L):
    """empirical Bernstein half-width from sum, sum of squares, count, range, L=ln(4/delta2)."""
    var = max(0.0, (s2 - s1 * s1 / n) / (n - 1))
    return math.sqrt(2 * var * L / n) + 7 * rng * L / (3 * (n - 1))

def eb_from_array(z, rng, L):
    return eb_from_moments(float(z.sum()), float((z * z).sum()), len(z), rng, L)

# ---------- data & models ----------

FEATS = ["user_active_degree", "follow_user_num_range", "fans_user_num_range",
         "friend_user_num_range", "register_days_range"]

def load_kuairand_pure(data_dir, groups_csv):
    vid = pd.read_csv(f"{data_dir}/video_features_basic_pure.csv", usecols=["video_id", "author_id"])
    usr = pd.read_csv(f"{data_dir}/user_features_pure.csv")
    groups = pd.read_csv(groups_csv).set_index("author_id")["group"]
    std = pd.concat([
        pd.read_csv(f"{data_dir}/log_standard_4_08_to_4_21_pure.csv"),
        pd.read_csv(f"{data_dir}/log_standard_4_22_to_5_08_pure.csv"),
    ], ignore_index=True)
    rand = pd.read_csv(f"{data_dir}/log_random_4_22_to_5_08_pure.csv")
    v2a = vid.set_index("video_id")["author_id"]
    for df in (std, rand):
        df["author_id"] = df["video_id"].map(v2a)
    std = std.dropna(subset=["author_id"]).copy()
    rand = rand.dropna(subset=["author_id"]).copy()
    std["g"] = std["author_id"].astype(np.int64).map(groups).astype(int)
    rand["g"] = rand["author_id"].astype(np.int64).map(groups).astype(int)
    X_all = pd.get_dummies(usr.set_index("user_id")[FEATS].astype(str), dtype=np.float32)
    std = std.merge(X_all, left_on="user_id", right_index=True, how="inner")
    rand = rand.merge(X_all, left_on="user_id", right_index=True, how="inner")
    return std, rand, list(X_all.columns)

def build_fold(std, rand, feat_cols, M, ef, fold_seed=0, reward="is_click"):
    """train per-group models on train fold, return eval-fold arrays + Q + priors."""
    if fold_seed == 0:
        fold_map = None                          # primary split: uid % 2 (reproducibility)
    else:
        uids = np.union1d(std["user_id"].unique(), rand["user_id"].unique())
        rg = np.random.default_rng(1000 + fold_seed)
        fold_map = pd.Series(rg.integers(0, 2, len(uids)), index=uids)

    def fold_of(uid):
        return uid % 2 if fold_map is None else uid.map(fold_map)
    tf = 1 - ef
    sub = std[fold_of(std["user_id"]) == tf]
    rnd = rand[fold_of(rand["user_id"]) == ef]
    Xe = rnd[feat_cols].to_numpy(dtype=np.float32)
    Qe = np.zeros((len(rnd), M), dtype=np.float32)
    prior = {}
    for g in range(M):
        sg = sub[sub["g"] == g]
        prior[g] = (float(sg[reward].sum()), int(len(sg)))
        if len(sg) >= 50 and sg[reward].nunique() > 1:
            clf = LogisticRegression(max_iter=300)
            clf.fit(sg[feat_cols].to_numpy(dtype=np.float32), sg[reward].to_numpy())
            # chunked scoring: sklearn upcasts to float64 internally, so a full
            # pass would allocate hundreds of MB on large evaluation folds
            for lo in range(0, len(Xe), 50000):
                hi = min(lo + 50000, len(Xe))
                Qe[lo:hi, g] = clf.predict_proba(Xe[lo:hi])[:, 1]
        else:
            Qe[:, g] = prior[g][0] / max(prior[g][1], 1)
    uid = rnd["user_id"].to_numpy()
    _, uidx = np.unique(uid, return_inverse=True)
    return dict(Q=Qe, R=rnd[reward].to_numpy(dtype=np.float32),
                G=rnd["g"].to_numpy(), U=uidx, n_users=uidx.max() + 1, prior=prior)

# ---------- game engine ----------

def softmax_rows(S, beta):
    A = S / beta
    A -= A.max(axis=1, keepdims=True)
    np.exp(A, out=A)
    A /= A.sum(axis=1, keepdims=True)
    return A

def policy_matrix(fold, cmask, game, beta, prior_mode="coalition_mean"):
    """P (n x M) serving distribution for coalition given by boolean cmask."""
    n, M = fold["Q"].shape
    Cl = np.where(cmask)[0]
    if game == "cat" and len(Cl) == 0:
        return None
    pr = fold["prior"]
    if prior_mode == "coalition_mean":
        sc = sum(pr[g][0] for g in Cl); nn = sum(pr[g][1] for g in Cl)
        mu = sc / nn if nn > 0 else 0.0
    else:  # "global_mean": leak-free constant from train-fold overall
        sc = sum(pr[g][0] for g in range(M)); nn = sum(pr[g][1] for g in range(M))
        mu = sc / nn if nn > 0 else 0.0
    S = np.full((n, M), mu, dtype=np.float32)
    if len(Cl):
        S[:, Cl] = fold["Q"][:, Cl]
    if game == "cat":
        P = np.zeros((n, M), dtype=np.float32)
        P[:, Cl] = softmax_rows(S[:, Cl], beta)
        return P
    return softmax_rows(S, beta)

def evaluate_game(fold, p0, game, beta, L, prior_mode="coalition_mean",
                  keep_rows=False, masks=None):
    """evaluate all coalitions; returns per-coalition stats + user sums (+ Z rows)."""
    n, M = fold["Q"].shape
    NC = 1 << M
    if masks is None:
        masks = np.array([[bool(c >> g & 1) for g in range(M)] for c in range(NC)])
    W0 = (1.0 / p0)[fold["G"]].astype(np.float32)
    B = float(1.0 / p0.min())
    out = np.zeros((NC, 4))  # ips, snips, eb, wsum_dev
    Usum = np.zeros((NC, fold["n_users"]), dtype=np.float32)
    Zrows = np.zeros((NC, n), dtype=np.float32) if keep_rows else None
    ar = np.arange(n)
    for c in range(NC):
        P = policy_matrix(fold, masks[c], game, beta, prior_mode)
        if P is None:
            continue
        w = P[ar, fold["G"]] * W0
        z = w * fold["R"]
        s1, s2 = float(z.sum()), float((z * z).sum())
        out[c, 0] = s1 / n
        out[c, 1] = s1 / max(float(w.sum()), 1e-9)
        out[c, 2] = eb_from_moments(s1, s2, n, B, L)
        out[c, 3] = abs(float(w.mean()) - 1.0)
        np.add.at(Usum[c], fold["U"], z)
        if keep_rows:
            Zrows[c] = z
    return dict(stats=out, Usum=Usum, Zrows=Zrows, masks=masks, B=B, n=n)

def masked_group_values(fold, p0, P, L):
    """u_g(pi) = E[w r 1{G=g}] for a given policy matrix P (Prop 5 payout)."""
    n, M = fold["Q"].shape
    W0 = (1.0 / p0)[fold["G"]].astype(np.float32)
    B = float(1.0 / p0.min())
    w = P[np.arange(n), fold["G"]] * W0
    z = w * fold["R"]
    u = np.zeros(M); eu = np.zeros(M)
    for g in range(M):
        zg = z * (fold["G"] == g)
        u[g] = float(zg.mean())
        eu[g] = eb_from_array(zg, B, L)
    return u, eu

# ---------- shapley ----------

def shapley_coeff_matrix(M):
    """A (M x 2^M): phi = A @ v_by_mask."""
    NC = 1 << M
    fact = [math.factorial(k) for k in range(M + 1)]
    A = np.zeros((M, NC))
    for c in range(NC):
        s = bin(c).count("1")
        for i in range(M):
            if c >> i & 1:
                A[i, c] += fact[s - 1] * fact[M - s] / fact[M]
            else:
                A[i, c] -= fact[s] * fact[M - s - 1] / fact[M]
    return A

def shapley_cert_sharp(eps, M):
    """err_i = sum_{C not ni i} c_|C| (eps(C|i) + eps(C))."""
    fact = [math.factorial(k) for k in range(M + 1)]
    err = np.zeros(M)
    for c in range(1 << M):
        s = bin(c).count("1")
        for i in range(M):
            if not (c >> i & 1):
                w = fact[s] * fact[M - s - 1] / fact[M]
                err[i] += w * (eps[c | (1 << i)] + eps[c])
    return err

def shapley_cert_delta(Zrows_folds, M, L, B):
    """Thm 3(b): per-marginal paired EB on D = Z(C|i)-Z(C), averaged over folds."""
    fact = [math.factorial(k) for k in range(M + 1)]
    err = np.zeros(M)
    for c in range(1 << M):
        s = bin(c).count("1")
        for i in range(M):
            if not (c >> i & 1):
                w = fact[s] * fact[M - s - 1] / fact[M]
                e_folds = []
                for Zr in Zrows_folds:
                    D = Zr[c | (1 << i)] - Zr[c]
                    e_folds.append(eb_from_array(D, 2 * B, L))
                err[i] += w * float(np.mean(e_folds))
    return err

# ---------- verdicts (Thm 2) ----------

def verdicts(v, eps, p_vec, eta_vec, masks):
    """three-state per coalition; p(C)=sum p_a, eta(C)=sum eta_a."""
    pC = masks @ p_vec
    etaC = masks @ eta_vec
    UB = v + eps - pC + etaC
    LB = v - eps - pC - etaC
    state = np.where(UB <= 0, "stable", np.where(LB > 0, "BLOCKED", "undecidable"))
    return pd.DataFrame(dict(pC=pC, UB=UB, LB=LB, state=state))

def least_core(v, masks):
    """min e s.t. p(C) >= v(C)-e for all C, sum p = v(grand)."""
    NC, M = masks.shape
    c = np.zeros(M + 1); c[-1] = 1.0
    rows, b = [], []
    for cc in range(1, NC - 1):
        rows.append(np.concatenate([-masks[cc].astype(float), [-1.0]]))
        b.append(-v[cc])
    A_eq = np.concatenate([np.ones(M), [0.0]])[None, :]
    res = linprog(c, A_ub=np.array(rows), b_ub=np.array(b),
                  A_eq=A_eq, b_eq=[v[-1]], bounds=[(None, None)] * (M + 1),
                  method="highs")
    return res.x[-1], res.x[:M]

# ---------- bootstrap ----------

def cluster_bootstrap_v(Usum_folds, Ucnt_folds, nboot, seed=0):
    """user-level bootstrap of v (fold-averaged); returns (nboot, NC)."""
    rng = np.random.default_rng(seed)
    NC = Usum_folds[0].shape[0]
    out = np.zeros((nboot, NC))
    for b in range(nboot):
        acc = np.zeros(NC)
        for Us, cnt in zip(Usum_folds, Ucnt_folds):
            U = Us.shape[1]
            idx = rng.integers(0, U, U)
            acc += Us[:, idx].sum(axis=1) / max(float(cnt[idx].sum()), 1.0)
        out[b] = acc / len(Usum_folds)
    return out
