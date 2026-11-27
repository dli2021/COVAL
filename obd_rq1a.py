# -*- coding: utf-8 -*-
"""
RQ1(a) — validate the COVAL estimation machinery on OBD dual-policy ground truth.

Protocol (standard OBP evaluation-of-OPE, Saito et al. 2020):
  target policy = empirical (item|position) distribution of the OTHER log
  (time-averaged policy; stationarity caveat noted in report);
  estimate its value from the source log via IPS / SNIPS with logged pscores;
  ground truth = on-policy mean click of the target log;
  certificate = empirical-Bernstein 95% CI on the IPS mean (B = max realized weight bound).

Outputs: results/obd_rq1a_report.md
"""
import os, math
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "data", "obd_full", "open_bandit_dataset")
CAMPAIGNS = ["all", "men", "women"]
DTYPES = {"item_id": np.int16, "position": np.int8, "click": np.int8,
          "propensity_score": np.float32}

def load(policy, camp):
    p = os.path.join(ROOT, policy, camp, f"{camp}.csv")
    df = pd.read_csv(p, usecols=list(DTYPES), dtype=DTYPES)
    return df

def emp_policy(df):
    """empirical P(item | position)"""
    tab = df.groupby(["position", "item_id"]).size().unstack(fill_value=0)
    return (tab.T / tab.sum(axis=1)).T  # rows: position, cols: item

def eb_halfwidth(z, B, delta=0.05):
    n = len(z)
    v = float(z.var(ddof=1))
    L = math.log(2.0 / delta)
    return math.sqrt(2 * v * L / n) + 7 * B * L / (3 * (n - 1))

def estimate(source, pi_target):
    """IPS/SNIPS of target policy value from source log."""
    pos = source["position"].to_numpy()
    act = source["item_id"].to_numpy()
    r = source["click"].to_numpy(dtype=np.float64)
    ps = source["propensity_score"].to_numpy(dtype=np.float64)
    # lookup pi_target(a|pos)
    P = pi_target.reindex(sorted(source["position"].unique())).fillna(0.0)
    lut = np.zeros((P.index.max() + 1, int(pi_target.columns.max()) + 1))
    for posv in P.index:
        lut[posv, P.columns.to_numpy()] = P.loc[posv].to_numpy()
    w = lut[pos, act] / np.clip(ps, 1e-8, None)
    z = w * r
    ips = float(z.mean())
    snips = float(z.sum() / max(w.sum(), 1e-9))
    B = float(w.max())
    eb = eb_halfwidth(z, B)
    return ips, snips, eb, B, float(w.mean()), len(z)

def main():
    rep = ["# RQ1(a): OBD dual-policy validation of the OPE layer\n",
           "protocol: time-averaged empirical target policy (OBP standard); "
           "95% EB certificates on IPS; SNIPS reported alongside.\n"]
    rows = []
    for camp in CAMPAIGNS:
        logs = {"random": load("random", camp), "bts": load("bts", camp)}
        gt = {k: float(v["click"].mean()) for k, v in logs.items()}
        pol = {k: emp_policy(v) for k, v in logs.items()}
        for src, tgt in [("random", "bts"), ("bts", "random")]:
            ips, snips, eb, B, wmean, n = estimate(logs[src], pol[tgt])
            cov = abs(ips - gt[tgt]) <= eb
            rows.append(dict(campaign=camp, direction=f"{src}->{tgt}",
                             n_source=n, ground_truth=gt[tgt],
                             ips=ips, snips=snips, eb95=eb,
                             rel_err_ips=abs(ips - gt[tgt]) / gt[tgt],
                             rel_err_snips=abs(snips - gt[tgt]) / gt[tgt],
                             max_w=B, mean_w=wmean, covered=cov))
            print(rows[-1])
        del logs
    T = pd.DataFrame(rows)
    rep.append(T.to_markdown(index=False, floatfmt=".4f"))
    cov_rate = T["covered"].mean()
    rep.append(f"\nCI coverage: {T['covered'].sum()}/{len(T)} = {cov_rate:.0%} "
               f"(nominal 95%; small-family check)")
    rep.append("\ncaveats: BTS is nonstationary within the week; the time-averaged "
               "empirical target policy is the OBP-standard approximation — residual "
               "gap between on-policy mean and averaged-policy value is folded into "
               "the reported error (conservative for us).")
    with open(os.path.join(os.path.dirname(__file__), "results", "obd_rq1a_report.md"),
              "w", encoding="utf-8") as f:
        f.write("\n".join(rep))
    print(f"\ncoverage {cov_rate:.0%} — report written")

if __name__ == "__main__":
    main()
