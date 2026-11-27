# -*- coding: utf-8 -*-
"""Semi-synthetic ground truth for the coalition audit.

A world in which every coalition value is known exactly, built from the real
log so that its scale, sparsity and user heterogeneity are realistic:

  * the true click model q*(x, g) is a per-group logistic fitted on the
    randomized slice of all users (the unbiased slice);
  * the training map is exactly the paper's: per-group models fitted on the
    production log of the training-fold users, served by softmax;
  * the user population is the real evaluation fold (profiles x_u and real
    per-user impression counts N_u);
  * each replicate draws users i.i.d. from that population, gives each a
    random effect b_u ~ N(0, sigma^2) on the logit scale (sigma fitted to the
    real log's within-user residual covariance, so impressions of one user
    are dependent as in the data), draws each impression's group i.i.d. from
    the true assignment shares p, draws rewards
    r ~ Bernoulli(sigmoid(logit q*(x_u, g) + b_u)), and draws an independent "other fold"
    sample from which the shares p_hat and the propensity term rho are
    estimated, exactly as the real pipeline does.

The true creator-game value of coalition C is
    v*(C) = mean_u  sum_{g in C} pi_C(g | x_u) q*(x_u, g),
its true Shapley values follow exactly, and the true blocking verdict compares
v*(C) with the engagement payout computed from v*([M]).

Certificates use the paper's L for each M (no re-tuning). We report
simultaneous coverage, Shapley error, and verdict errors.

Usage: python synthetic.py M R     e.g.  python synthetic.py 8 100
  env SYN_UNIT=imp   certify with impressions as the unit (the contract the
                     paper rejects), to show it under-covers
  env SYN_SIGMA=0    no random effect (independent impressions)
  env SYN_TAG=_imp   suffix for the output files
"""
import json, math, os, sys, time
import numpy as np
import pandas as pd
from scipy.stats import kendalltau
import gm
import coval_lib as cv
import granularity as gr
from contract import eb_halfwidth

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
BETA = 0.02


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_sigma(rand, qstar):
    """Moment estimate of the per-user random-effect scale on the logit scale.

    Under r_j ~ Bernoulli(sigmoid(logit q_j + b_u)) with b_u ~ N(0, s^2), to first
    order Cov(r_j, r_k) = s^2 q_j(1-q_j) q_k(1-q_k) for two impressions of the
    same user. Matching the observed within-user residual covariance gives
    s^2 = sum_u [(sum_j e_j)^2 - sum_j v_j] / sum_u [(sum_j v_j)^2 - sum_j v_j^2],
    with e_j = r_j - q_j and v_j = q_j(1-q_j).
    """
    q = qstar[rand["prof"], rand["g"]].astype(np.float64)
    e = rand["r"] - q; v = q * (1 - q)
    _, inv = np.unique(rand["user"], return_inverse=True)
    se = np.bincount(inv, weights=e); sv = np.bincount(inv, weights=v)
    sv2 = np.bincount(inv, weights=v * v)
    num = float((se ** 2 - sv).sum()); den = float((sv ** 2 - sv2).sum())
    return math.sqrt(max(num / den, 0.0))


def main():
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    R = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    unit = os.environ.get("SYN_UNIT", "user")          # contract under test
    sig_env = os.environ.get("SYN_SIGMA", "fit")        # per-user random effect
    tag = os.environ.get("SYN_TAG", "")
    L = gr.L_for(M)
    NC = 1 << M
    mks = gm.masks_for(M)
    A = cv.shapley_coeff_matrix(M)
    std, rand, Xp, v2a, authors = gr.load_raw()
    grp = gr.groups_for(M, std, v2a, authors)
    a2g = grp.set_index("author_id")["group"]
    for d in (std, rand):
        d["g"] = pd.Series(d["author"]).map(a2g).to_numpy().astype(np.int16)

    # ground-truth click model: fitted on the randomized slice, all users
    qstar, _ = gm.fit_models(rand, Xp, np.ones(len(rand["g"]), bool), M)
    qstar = qstar.astype(np.float64)
    sigma = fit_sigma(rand, qstar) if sig_env == "fit" else float(sig_env)
    # marginal mean of sigmoid(logit q + sigma Z) by Gauss-Hermite quadrature
    t, w = np.polynomial.hermite.hermgauss(40)
    lq = logit(qstar)
    mstar = sum(wk * (1 / (1 + np.exp(-(lq + math.sqrt(2) * sigma * tk))))
                for tk, wk in zip(t, w)) / math.sqrt(math.pi)
    p_true = np.bincount(rand["g"], minlength=M) / len(rand["g"])
    # training map: the paper's, on the production log of the odd-parity users
    tr = (std["user"] % 2) == 1
    Q, prior = gm.fit_models(std, Xp, tr, M)
    # population: even-parity users, with their profiles and real N_u
    ev = (rand["user"] % 2) == 0
    uid, inv = np.unique(rand["user"][ev], return_inverse=True)
    Nu_pop = np.bincount(inv)
    prof_pop = np.zeros(len(uid), np.int64)
    prof_pop[inv] = rand["prof"][ev]
    n_other = int((~ev).sum())
    npf = Xp.shape[0]
    wprof = np.bincount(prof_pop, minlength=npf) / len(uid)
    vol = np.bincount(std["g"], weights=std["r"], minlength=M)
    share = vol / vol.sum()

    # exact truth for every coalition (estimand weights users equally)
    vstar = np.zeros(NC); ustar = np.zeros((NC, M))
    for c in range(NC):
        S = gm.serving(Q, prior, mks[c], BETA).astype(np.float64)
        per = wprof @ (S * mstar)                      # (M,) per-member truth
        ustar[c] = per
        vstar[c] = per[mks[c]].sum()
    phistar = A @ vstar
    SC = mks.astype(float) @ share
    xs = np.vstack([vstar - SC * vstar[-1], vstar - mks.astype(float) @ ustar[-1]])
    TOL = 1e-12                                        # exact ties (e.g. the grand coalition)
    true_blk = xs[:, 1:] > TOL

    SG = gm.serving(Q, prior, mks[-1], BETA).astype(np.float64)
    rng = np.random.default_rng(20261125)
    rows = []
    t0 = time.time()
    for b in range(R):
        tb = time.time()
        users = rng.integers(0, len(uid), len(uid))
        Nu = Nu_pop[users]
        uinv = np.repeat(np.arange(len(users)), Nu)
        pr = prof_pop[users][uinv]
        g = rng.choice(M, size=len(uinv), p=p_true).astype(np.int16)
        bu = sigma * rng.standard_normal(len(users))
        qq = 1 / (1 + np.exp(-(lq[pr, g] + bu[uinv])))
        r = (rng.random(len(uinv)) < qq).astype(np.float32)
        # independent other-fold sample for the shares, as in the pipeline
        cnt = rng.multinomial(n_other, p_true).astype(np.float64)
        p0 = cnt / n_other
        rho = max(eb_halfwidth(cnt[k], cnt[k], n_other, 1.0, L) / p0[k] for k in range(M))
        F = gm.eval_fold(Q, prior, BETA, M, g, r, pr.astype(np.int16), uinv,
                         len(users), p0, rho, L, share, unit=unit)
        vC, eC, Uper, Eper = F["vC"], F["eC"], F["Uper"], F["Eper"]
        # standard errors of the grand-coalition estimate under the two contracts
        zG = (SG[pr, g] / p0[g] * r).astype(np.float64)
        Uq = len(users); aj = 1.0 / (Uq * Nu[uinv])
        vG = float((aj * zG).sum())
        se_imp = math.sqrt(float(np.var(zG, ddof=1)) * float((aj * aj).sum()))
        Tu = np.bincount(uinv, weights=zG, minlength=Uq) / Nu
        se_user = float(np.std(Tu, ddof=1)) / math.sqrt(Uq)
        cov_v = np.abs(vC - vstar) <= eC
        cov_u = np.abs(Uper - ustar) <= Eper
        cov_phi = np.abs(F["phi"] - phistar) <= F["eps_phi"]
        cov_x = np.abs(F["Dh"] - xs) <= F["eD"]
        d, e = F["Dh"][:, 1:], F["eD"][:, 1:]
        blk = d - e > 0; stb = d + e <= 0
        wrong = int((blk & ~true_blk).sum() + (stb & true_blk).sum())
        if b == 0 and not tag:   # one replicate in full, for the paper's validation figure
            st = np.where(blk[0], "BLOCKED", np.where(stb[0], "stable", "undecidable"))
            np.savez(os.path.join(OUT, f"synthetic_M{M}_rep0.npz"), vC=vC, eC=eC,
                     vstar=vstar, phi=F["phi"], eps_phi=F["eps_phi"], phistar=phistar,
                     Dh=F["Dh"], eD=F["eD"], xstar=xs, state=st, true_block=true_blk[0])
        tau = kendalltau(F["phi"], phistar).correlation
        rec = [float((blk[k] & true_blk[k]).sum() / max(true_blk[k].sum(), 1)) for k in (0, 1)]
        rows.append(dict(rep=b, all_v=bool(cov_v.all()), all_u=bool(cov_u.all()),
                         all_phi=bool(cov_phi.all()), all_x=bool(cov_x.all()),
                         frac_v=float(cov_v.mean()),
                         slack=float(np.median(np.abs(vC - vstar)[1:] / eC[1:])),
                         share_err_pts=float(100 * np.abs(F["phi"] / vC[-1]
                                                          - phistar / vstar[-1]).max()),
                         tau=float(tau), wrong_verdicts=wrong,
                         recall_eng=rec[0], recall_theory=rec[1],
                         decisive_eng=float((blk[0] | stb[0]).mean()),
                         decisive_theory=float((blk[1] | stb[1]).mean()),
                         vG=vG, se_imp=se_imp, se_user=se_user,
                         median_eps=float(np.median(eC[1:])), rho=float(rho),
                         secs=round(time.time() - tb, 2)))
        if b % 10 == 0:
            print(f"  M={M} {unit} sigma={sigma:.3f} rep {b}/{R} ({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    out = dict(M=M, R=R, L=L, unit=unit, sigma=sigma,
               true_blocked_eng=int(true_blk[0].sum()), true_blocked_theory=int(true_blk[1].sum()),
               true_head_share=float(phistar[-1] / vstar[-1]), head_paid=float(share[-1]),
               simultaneous_coverage_values=float(df.all_v.mean()),
               simultaneous_coverage_members=float(df.all_u.mean()),
               simultaneous_coverage_shapley=float(df.all_phi.mean()),
               simultaneous_coverage_excess=float(df.all_x.mean()),
               per_coalition_coverage=float(df.frac_v.mean()),
               median_slack=float(df.slack.median()),
               max_share_err_pts_median=float(df.share_err_pts.median()),
               max_share_err_pts_p95=float(df.share_err_pts.quantile(0.95)),
               kendall_tau_mean=float(df.tau.mean()),
               wrong_verdicts_total=int(df.wrong_verdicts.sum()),
               recall_eng_mean=float(df.recall_eng.mean()),
               recall_theory_mean=float(df.recall_theory.mean()),
               decisive_eng_mean=float(df.decisive_eng.mean()),
               decisive_theory_mean=float(df.decisive_theory.mean()),
               median_eps_mean=float(df.median_eps.mean()),
               sd_grand_empirical=float(df.vG.std(ddof=1)),
               se_user_over_sd=float(df.se_user.mean() / df.vG.std(ddof=1)),
               se_imp_over_sd=float(df.se_imp.mean() / df.vG.std(ddof=1)),
               secs_per_rep=float(df.secs.mean()))
    if os.environ.get("SYN_REP0_ONLY"):
        return
    name = f"synthetic_M{M}{tag}"
    df.to_csv(os.path.join(OUT, f"{name}_reps.csv"), index=False)
    json.dump(out, open(os.path.join(OUT, f"{name}.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
