# -*- coding: utf-8 -*-
"""Specification surface: reproduces Table 7 of the paper, one row per configuration.

Head columns use the DIRECT per-user Shapley certificate (Theorem 4.3) and the
ratio upper bound (phi+eps)/(v-eps_v), since a share is a ratio of two estimated
quantities. Run with the same NFAM as every other script, or the certificates are
not simultaneous.
"""
import json, os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")

# (audit tag, direct-shapley tag or None to read it from the audit json, label)
CFG = [("main", "", "Default"),
       ("b001", "_b001", r"$\beta{=}0.01$, concentrated"),
       ("b005", "_b005", r"$\beta{=}0.05$, dispersed"),
       ("pooled", None, "Pooled training map"),
       ("gmean", "_gmean", "Conservative prior"),
       ("pooled_gmean", None, "Pooled, conservative prior"),
       ("lview", "_lview", "Long-view reward"),
       ("quality", "_quality", "Quality grouping (positive)"),
       ("placebo", "_placebo", "Placebo grouping (negative)")]

rows = []
for tag, sdtag, label in CFG:
    ap = os.path.join(RES, f"leanaudit_{tag}.json")
    if not os.path.exists(ap):
        print("missing audit:", tag); continue
    a = json.load(open(ap))
    if sdtag is None:                      # pooled runs embed their own
        d = a["direct_shapley"]
        phi, up, paid = (d["shapley_share"][-1], d["share_upper"][-1],
                         a["payout_share"][-1])
        over = a["head_overpaid_certified"]
    else:
        sp = os.path.join(RES, f"shapley_direct{sdtag}.json")
        if not os.path.exists(sp):
            print("missing shapley:", tag); continue
        d = json.load(open(sp))
        phi, up, paid = (d["shapley_share"][-1], d["share_upper"][-1],
                         d["payout_share"][-1])
        over = d["head_overpaid_certified"]
    rows.append(dict(tag=tag, label=label, L=round(a["L"], 3),
                     blocked=a["engagement_share_paired"]["blocked"],
                     stable=a["engagement_share_paired"]["stable"],
                     theory_blocked=a["uM_grand_paired"]["blocked"],
                     theory_stable=a["uM_grand_paired"]["stable"],
                     blocked_unpaired=a["engagement_share"]["blocked"],
                     mono=a["monotonicity"]["violations"],
                     paid=round(paid * 100, 1), phi=round(phi * 100, 1),
                     upper=round(up * 100, 1), overpaid=bool(over)))

df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, "spec_surface.csv"), index=False)
pd.set_option("display.width", 200)
print(df.drop(columns=["tag"]).to_string(index=False))

if len(set(df.L)) != 1:
    print(f"\nWARNING: rows were produced under different L values {sorted(set(df.L))}; "
          "the certificates are NOT simultaneous. Re-run everything with one NFAM.")
else:
    print(f"\nall rows at L = {df.L.iloc[0]}, so the verdicts hold simultaneously")

print("\nLaTeX body:")
for _, r in df.iterrows():
    print(f"{r.label} & {r.blocked} & {r.theory_blocked} & {r.mono} & {r.paid} & {r.phi} & {r.upper} & "
          f"{'yes' if r.overpaid else 'no'} \\\\")
