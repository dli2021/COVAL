# -*- coding: utf-8 -*-
"""Checks of the sampling assumptions behind Theorem 1 on the randomized slice,
and the monotone certified least-core interval.

  (a) non-informative cluster size: is the served group independent of how many
      randomized impressions a user receives? chi-square, heavy vs light users
      (median split of N_u) by group;
  (b) no carryover: does the previous impression's group change the click rate
      of the current one, within the current group? chi-square per current group;
  (c) stationarity: are the group shares constant over the 17 days?
      chi-square, day by group;
  plus Cramer's V for each, since with 1.2M impressions any test detects
  negligible departures, and the largest relative share deviation.

Least core: the least-core value e*(v) = min_x max_{C proper} v(C) - x(C),
x([M]) = v([M]), is non-decreasing in v(C) for proper C and non-increasing in
v([M]). On the event of Theorem 1 it therefore lies in
[e*(v_hat - eps on proper C, v_hat + eps at [M]), e*(v_hat + eps, v_hat - eps at [M])].

Usage: python design_checks.py      (writes results/design_checks.json)
"""
import json, os
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
import coval_lib as cv

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "KuaiRand-Pure", "data")
OUT = os.path.join(HERE, "results")
M = 8


def cramer(t):
    chi2, p, dof, _ = chi2_contingency(t)
    n = t.sum(); k = min(t.shape) - 1
    return dict(chi2=float(chi2), dof=int(dof), p=float(p), cramers_v=float(np.sqrt(chi2 / (n * k))))


def main():
    grp = pd.read_csv(os.path.join(HERE, "author_groups.csv")).set_index("author_id")["group"]
    vid = pd.read_csv(f"{DATA}/video_features_basic_pure.csv", usecols=["video_id", "author_id"])
    df = pd.read_csv(f"{DATA}/log_random_4_22_to_5_08_pure.csv",
                     usecols=["user_id", "video_id", "date", "time_ms", "is_click"])
    df = df.merge(vid, on="video_id", how="inner")
    df["g"] = df["author_id"].map(grp).astype(int)
    out = {}
    # (a) heavy vs light
    nu = df.groupby("user_id").size()
    heavy = df["user_id"].map(nu > nu.median())
    t = pd.crosstab(heavy, df["g"]).to_numpy()
    sh = t / t.sum(axis=1, keepdims=True)
    out["heavy_vs_light"] = dict(cramer(t), max_abs_share_diff=float(np.abs(sh[0] - sh[1]).max()),
                                 max_rel_share_diff=float((np.abs(sh[0] - sh[1]) / sh.mean(0)).max()))
    # (c) day by group
    t = pd.crosstab(df["date"], df["g"]).to_numpy()
    sh = t / t.sum(axis=1, keepdims=True); pbar = t.sum(0) / t.sum()
    out["day_by_group"] = dict(cramer(t), days=int(t.shape[0]),
                               max_rel_daily_deviation=float((np.abs(sh - pbar) / pbar).max()))
    # (b) carryover: previous impression's group vs current click, within current group
    df = df.sort_values(["user_id", "time_ms"], kind="stable")
    prev = df.groupby("user_id")["g"].shift(1)
    d2 = df[prev.notna()].assign(prev=prev[prev.notna()].astype(int))
    per = []
    for g in range(M):
        s = d2[d2.g == g]
        t = pd.crosstab(s["prev"], s["is_click"]).to_numpy()
        ctr = t[:, 1] / t.sum(1)
        per.append(dict(group=g, **cramer(t), ctr_range=float(ctr.max() - ctr.min()),
                        ctr_mean=float(s.is_click.mean())))
    out["carryover"] = dict(per_group=per, max_cramers_v=max(x["cramers_v"] for x in per),
                            max_ctr_range=max(x["ctr_range"] for x in per))
    # monotone certified least-core interval for the default audit
    z = np.load(os.path.join(OUT, "leanaudit_main.npz"))
    vC, eC = z["vC"], z["eC"]
    mk = np.array([[c >> i & 1 for i in range(M)] for c in range(1 << M)], float)
    lo_v = vC - eC; lo_v[-1] = vC[-1] + eC[-1]; lo_v[0] = 0.0
    hi_v = vC + eC; hi_v[-1] = vC[-1] - eC[-1]; hi_v[0] = 0.0
    lo, _ = cv.least_core(lo_v, mk); hi, _ = cv.least_core(hi_v, mk); pt, _ = cv.least_core(vC, mk)
    out["least_core_monotone"] = dict(point=float(pt), lower=float(lo), upper=float(hi),
                                      empty_core_certified=bool(lo > 0))
    zi = np.load(os.path.join(OUT, "leanaudit_imp.npz"))
    vI, eI = zi["vC"], zi["eC"]
    lo_v = vI - eI; lo_v[-1] = vI[-1] + eI[-1]; lo_v[0] = 0.0
    hi_v = vI + eI; hi_v[-1] = vI[-1] - eI[-1]; hi_v[0] = 0.0
    lo, _ = cv.least_core(lo_v, mk); hi, _ = cv.least_core(hi_v, mk)
    out["least_core_monotone_imp"] = dict(lower=float(lo), upper=float(hi))
    json.dump(out, open(os.path.join(OUT, "design_checks.json"), "w"), indent=1)
    print(json.dumps({k: (v if k != "carryover" else {kk: vv for kk, vv in v.items() if kk != "per_group"})
                      for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
