# -*- coding: utf-8 -*-
"""Paired balancedness test for an empty core (singleton partition).

By the Bondareva-Shapley theorem the core is empty if some balanced collection
has weighted value above v([M]); the partition into singletons is the simplest:
B = sum_a v({a}) - v([M]) > 0 implies an empty core. B is the mean of the
per-user statistic B_u = sum_a T_u({a}) - T_u([M]). Each impression enters
exactly one singleton term (its own group's), so sum_a T_u({a}) is in [0, W] and
B_u in [-W, W]; it is certified once (paired), with propensity term rho (sum_a vbar({a}) + vbar([M])).

This test was added after review. It is computed at the same per-statement
level as the declared family (L of the main audit) for two configurations, so
it is a separate statement, not a member of the declared family.

Usage: python balancedness.py      (writes results/balancedness.json)
"""
import json, os
import numpy as np
import lean_extra as le
from lean_audit import M, NC, L, OUT
from contract import eb_halfwidth, corrected


def run(prior):
    packs, share = le.per_user_tables(prior_mode=prior)
    Bh = eps = 0.0
    for p in packs:
        T = p["T"]; U = p["U"]; W = p["W"]; rho = p["rho"]
        sing = [1 << a for a in range(M)]
        Bu = T[sing].sum(axis=0) - T[-1]
        e0 = eb_halfwidth(Bu.sum(), (Bu * Bu).sum(), U, 2 * W, L)
        assert T[sing].sum(axis=0).max() <= W + 1e-9
        up = [T[c].mean() + corrected(eb_halfwidth(T[c].sum(), (T[c] ** 2).sum(), U, W, L),
                                      T[c].mean(), rho) for c in sing + [NC - 1]]
        Bh += 0.5 * Bu.mean(); eps += 0.5 * (e0 + rho * sum(up))
    return dict(B=float(Bh), eps=float(eps), lower=float(Bh - eps),
                empty_core_certified=bool(Bh - eps > 0))


def main():
    out = {"L": L, "coalition_mean": run("coalition_mean"), "global_mean": run("global_mean")}
    json.dump(out, open(os.path.join(OUT, "balancedness.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
