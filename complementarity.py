# -*- coding: utf-8 -*-
"""Does other creators' data help predict a creator group's own audience?

This is what "data complementarity" has to mean, and it is NOT what monotonicity
of v_C measures: v_C(C) = sum_{a in C} u_a(pi_C) gains a non-negative term when a
group joins, so its monotonicity is close to structural and holds under the
separable map too.

The honest test: for group g, fit the pooled model on the coalition {g} alone and
on the grand coalition, then compare held-out log-loss on g's OWN evaluation
impressions. Under the separable map this difference is identically zero, because
g's model never sees another group's data.
"""
import os, json, math
import numpy as np
from lean_audit import load_lean, M, NC, OUT
from lean_pooled import build_counts, fit_pooled

EPS = 1e-12


def logloss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def main():
    std, rand, Xp = load_lean("is_click")
    npf = Xp.shape[0]
    rows = {g: [] for g in range(M)}
    for ef in (0, 1):
        tr = (std["user"] % 2) == (1 - ef)
        ev = (rand["user"] % 2) == ef
        c1, ct = build_counts(std, tr, npf)
        g_ev, r_ev, pr_ev = rand["g"][ev], rand["r"][ev], rand["prof"][ev]
        Qgrand, _, _ = fit_pooled(Xp, c1, ct, np.arange(M))
        for g in range(M):
            Qsolo, _, _ = fit_pooled(Xp, c1, ct, np.array([g]))
            sel = g_ev == g
            y = r_ev[sel].astype(np.float64)
            p_solo = Qsolo[pr_ev[sel], g].astype(np.float64)
            p_pool = Qgrand[pr_ev[sel], g].astype(np.float64)
            rows[g].append((logloss(p_solo, y), logloss(p_pool, y), int(sel.sum())))
    out = {}
    gains = []
    for g in range(M):
        solo = np.mean([a for a, b, n in rows[g]])
        pool = np.mean([b for a, b, n in rows[g]])
        n = sum(n for a, b, n in rows[g])
        out[f"g{g}"] = dict(logloss_solo=solo, logloss_pooled=pool,
                            gain=solo - pool, n_eval=n)
        gains.append(solo - pool)
        print(f"g{g}: solo {solo:.6f}  pooled {pool:.6f}  gain {solo-pool:+.6f}  n={n}")
    gains = np.array(gains)
    out["summary"] = dict(mean_gain=float(gains.mean()),
                          groups_improved=int((gains > 0).sum()),
                          max_gain=float(gains.max()), min_gain=float(gains.min()),
                          separable_gain_by_construction=0.0)
    print(f"\n{int((gains>0).sum())}/{M} groups predict their own audience better "
          f"when other groups' data is pooled in; mean log-loss gain "
          f"{gains.mean():+.6f}, max {gains.max():+.6f}")
    print("Under the separable map this gain is exactly 0 for every group.")
    json.dump(out, open(os.path.join(OUT, "complementarity.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
