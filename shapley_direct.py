# -*- coding: utf-8 -*-
"""Direct per-user Shapley certificates, and the ratio bound on a share.

phi_i is already an average over independent users:

    Phi_u^i = sum_{C subset [M]\\i} c_{|C|} ( T_u(C+i) - T_u(C) ),
    phi_hat_i = (1/U) sum_u Phi_u^i    exactly.

So empirical Bernstein applies to Phi_u^i directly, with range 2W. That is one
family member per (player, game) instead of 2*M*2^(M-1) paired marginals, and
the width tracks the true correlation across coalitions instead of a triangle
inequality over 2^(M-1) radii.

We also report the SHARE bound correctly. phi_i / v([M]) is a ratio of two
estimated quantities, so its certified upper end is
(phi_hat + eps_phi) / (v_hat - eps_v), not (phi_hat + eps_phi) / v_hat.

Usage: python shapley_direct.py [tag] [beta] [prior] [reward]
"""
import os, sys, math, json
import numpy as np
import lean_extra as le
from contract import corrected
from lean_audit import M, NC, OUT, L, masks

fact = [math.factorial(k) for k in range(M + 1)]
COEF = np.array([fact[bin(c).count("1")] * fact[M - bin(c).count("1") - 1] / fact[M]
                 for c in range(NC)])


def eb(x, rng_b):
    n = len(x)
    v = float(np.var(x, ddof=1))
    return math.sqrt(2 * v * L / n) + 7 * rng_b * L / (3 * (n - 1))


def run(tag="", beta=0.02, prior="coalition_mean", reward="is_click"):
    packs, share = le.per_user_tables(beta=beta, prior_mode=prior, reward=reward)
    W = max(p["W"] for p in packs)
    vC = 0.5 * sum(p["T"].mean(axis=1) for p in packs)
    # per-fold corrected coalition half-widths (certified propensity term)
    for p in packs:
        vm = p["T"].mean(axis=1)
        p["ec"] = np.array([corrected(eb(p["T"][c], p["W"]), vm[c], p["rho"])
                            for c in range(NC)])
        p["up"] = vm + p["ec"]
    eps_v = 0.5 * sum(p["ec"][NC - 1] for p in packs)

    phi = np.zeros(M); eps_direct = np.zeros(M); eps_tri = np.zeros(M)
    for i in range(M):
        without = np.where(~masks[:, i])[0]
        with_i = without | (1 << i)
        w = COEF[without]
        acc_phi = 0.0; acc_eps = 0.0
        for p in packs:
            T = p["T"]
            Phi_u = w @ (T[with_i] - T[without])       # (U,)
            acc_phi += 0.5 * float(Phi_u.mean())
            acc_eps += 0.5 * (eb(Phi_u, 2 * p["W"])
                              + p["rho"] * float(w @ (p["up"][with_i] + p["up"][without])))
        phi[i] = acc_phi; eps_direct[i] = acc_eps
        # triangle-inequality comparison, the bound the paper used before
        tri = 0.0
        for p in packs:
            T = p["T"]
            e_with = p["ec"][with_i]
            e_wo = p["ec"][without]
            tri += 0.5 * float(w @ (e_with + e_wo))
        eps_tri[i] = tri

    g = float(vC[-1])
    sh = phi / g
    # correct ratio bound: numerator up, denominator down
    up = (phi + eps_direct) / max(g - eps_v, 1e-9)
    lo = np.maximum((phi - eps_direct) / (g + eps_v), 0.0)
    res = dict(tag=tag, beta=beta, prior=prior, reward=reward, L=L, W=W,
               v_grand=g, eps_v=float(eps_v),
               shapley=[float(x) for x in phi],
               shapley_share=[float(x) for x in sh],
               eps_direct=[float(x) for x in eps_direct],
               eps_triangle=[float(x) for x in eps_tri],
               tighten=[float(a / b) for a, b in zip(eps_direct, eps_tri)],
               share_upper=[float(x) for x in up],
               share_lower=[float(x) for x in lo],
               payout_share=[float(x) for x in share])
    res["head_overpaid_certified"] = bool(share[-1] > up[-1])
    res["tail_underpaid_certified"] = bool(share[0] < lo[0])
    json.dump(res, open(os.path.join(OUT, f"shapley_direct{tag}.json"), "w"), indent=2)
    print(f"[{tag or 'main'}] v={g:.4f} eps_v={eps_v:.4f}")
    print(f"  head: paid {share[-1]*100:.1f}%  phi {sh[-1]*100:.1f}%  "
          f"share upper {up[-1]*100:.1f}%  overpaid={res['head_overpaid_certified']}")
    print(f"  tail: paid {share[0]*100:.2f}%  phi {sh[0]*100:.1f}%  "
          f"share lower {lo[0]*100:.1f}%  underpaid={res['tail_underpaid_certified']}")
    print(f"  direct/triangle width ratio: {np.mean(res['tighten']):.3f} "
          f"(head {res['tighten'][-1]:.3f})")
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    run(a[0] if len(a) > 0 else "",
        float(a[1]) if len(a) > 1 else 0.02,
        a[2] if len(a) > 2 else "coalition_mean",
        a[3] if len(a) > 3 else "is_click")
