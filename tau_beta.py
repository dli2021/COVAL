# -*- coding: utf-8 -*-
"""Rank correlation between engagement volume and marginal data value.

Reproduces the three tau values quoted in the paper's RQ2 discussion: whether
the proxy creators are paid by is even directionally right depends on the
serving temperature, a parameter creators cannot observe.

Reads the coalition-value arrays written by lean_audit.py, so run
    NFAM=40 python lean_audit.py b001 0.01 coalition_mean is_click
    NFAM=40 python lean_audit.py main 0.02 coalition_mean is_click
    NFAM=40 python lean_audit.py b005 0.05 coalition_mean is_click
first. Point estimates; no certificate is claimed for the trend.
"""
import json, os, sys
import numpy as np
from scipy.stats import kendalltau
import coval_lib as cv

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
M = 8

if __name__ == "__main__":
    A = cv.shapley_coeff_matrix(M)
    out = {}
    for tag, beta in [("b001", 0.01), ("main", 0.02), ("b005", 0.05)]:
        f = os.path.join(RES, f"leanaudit_{tag}.npz")
        if not os.path.exists(f):
            sys.exit(f"missing {f}; run lean_audit.py for tag '{tag}' first")
        z = np.load(f)
        phiP = A @ z["vP"]                       # platform-game Shapley values
        tau = float(kendalltau(z["share"], phiP).correlation)
        out[f"beta={beta}"] = round(tau, 3)
        print(f"beta={beta}: tau(engagement volume, platform-game Shapley) = {tau:+.3f}")
    json.dump(out, open(os.path.join(RES, "tau_beta.json"), "w"), indent=1)
    print("wrote results/tau_beta.json")
